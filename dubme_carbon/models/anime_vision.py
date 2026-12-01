"""
Module 2: 2D Anime Lip-Flap Vision Detector & Cel-Preserving Lip Retargeter
===========================================================================
Why standard Wav2Lip fails on Anime:
  - 2D anime is drawn on 2s/3s (8-12 drawings/sec) with discrete cel-shaded mouth states
    (CLOSED, HALF_OPEN, OPEN, WIDE_SHOUT, CLENCHED_SMILE), sharp black ink line-art,
    and stylized non-photorealistic proportions.

Our Dual-Stage Solution:
  1. AnimeFlapVisionEncoder: Reads anime mouth ROI video frames [B, T_v, 3, H, W] and predicts
     discrete 5-class mouth-flap states + continuous aperture curve a_t in [0, 1] + syllable budget!
  2. AnimeLipRetargeter2D: When Hindi/Hinglish phrasing needs an adjusted mouth state on specific
     frames, takes the source anime ROI + character's own closed & open reference frames from the
     same scene + target viseme/aperture vector, and predicts a crisp masked 2D cel update that
     preserves sharp line-art!
"""

from __future__ import annotations

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from dubme_carbon.config import AnimeVisionConfig


class DepthwiseSeparableConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.pw(self.dw(x))))


class AnimeFlapVisionEncoder(nn.Module):
    """
    Detects 2D anime mouth-flap timelines from cropped mouth/lower-face ROIs [B, T_v, 3, H, W].
    """

    def __init__(self, cfg: AnimeVisionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c = cfg.vision_dim
        self.spatial = nn.Sequential(
            nn.Conv2d(3, c // 2, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            DepthwiseSeparableConv2d(c // 2, c // 2, stride=2),
            DepthwiseSeparableConv2d(c // 2, c, stride=2),
            nn.AdaptiveAvgPool2d(1),
        )
        # Temporal context across neighboring 24fps frames (captures 2s/3s anime hold patterns)
        self.temporal = nn.Sequential(
            nn.Conv1d(c, c, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(c, c, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.flap_head = nn.Conv1d(c, cfg.num_flap_classes, kernel_size=1)
        self.aperture_head = nn.Conv1d(c, 1, kernel_size=1)

    def forward(self, roi_frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        roi_frames: [B, T_v, 3, H, W] in [0, 1]
        Returns:
          - flap_logits: [B, T_v, 5]
          - aperture: [B, T_v] in [0, 1]
          - visual_features: [B, vision_dim, T_v]
          - estimated_syllable_budget: [B] integer tensor
        """
        B, Tv, C, H, W = roi_frames.shape
        flat = roi_frames.reshape(B * Tv, C, H, W)
        feat = self.spatial(flat).view(B, Tv, -1).transpose(1, 2)  # [B, D, Tv]
        feat = feat + self.temporal(feat)

        flap_logits = self.flap_head(feat).transpose(1, 2)  # [B, Tv, 5]
        aperture = torch.sigmoid(self.aperture_head(feat).squeeze(1))  # [B, Tv]

        # Estimate spoken syllable budget from open-mouth transitions + active open duration!
        is_open = (aperture > 0.38).float()
        # Count rising edges (closed -> open mouth flap) + sustained open holds (~3.5 frames/syllable @ 24fps)
        diffs = F.relu(is_open[:, 1:] - is_open[:, :-1])
        open_peaks = diffs.sum(dim=-1) + is_open[:, 0]
        sustained_syls = is_open.sum(dim=-1) / 3.5
        est_budget = torch.round(0.55 * open_peaks + 0.45 * sustained_syls).clamp(min=1.0, max=64.0).long()

        return {
            "flap_logits": flap_logits,
            "aperture": aperture,
            "visual_features": feat,
            "estimated_syllable_budget": est_budget,
        }


class AnimeLipRetargeter2D(nn.Module):
    """
    Cel-Preserving 2D Anime Mouth-Flap Neural Retargeter & Compositor.
    Inputs:
      - current_roi: [B, 3, H, W] original anime mouth frame
      - ref_closed_roi: [B, 3, H, W] character's closed-mouth reference from same scene
      - ref_open_roi: [B, 3, H, W] character's open-mouth reference from same scene
      - target_viseme_id: [B] in 0..11
      - target_aperture: [B, 1] in [0, 1]
    Outputs:
      - retargeted_roi: [B, 3, H, W] crisp cel-shaded anime mouth matching target Hindi audio
      - blend_mask: [B, 1, H, W] soft spatial edit mask localized to the mouth interior/lips
    """

    def __init__(self, cfg: AnimeVisionConfig, num_visemes: int = 12) -> None:
        super().__init__()
        self.cfg = cfg
        ch = cfg.retarget_channels
        self.viseme_emb = nn.Embedding(num_visemes, ch)
        self.aperture_proj = nn.Linear(1, ch)

        # 9 input image channels: [current_roi (3) || ref_closed (3) || ref_open (3)]
        self.enc1 = nn.Sequential(
            nn.Conv2d(9, ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
        )
        self.enc2 = DepthwiseSeparableConv2d(ch, ch * 2, stride=2)
        self.enc3 = DepthwiseSeparableConv2d(ch * 2, ch * 2, stride=2)

        self.cond_film = nn.Linear(ch, ch * 4)

        self.dec2 = nn.Sequential(
            nn.Conv2d(ch * 4, ch * 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, ch * 2),
            nn.SiLU(),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(ch * 3, ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
        )
        # Predict 3-channel RGB target sprite + 1-channel spatial alpha mask + 2-channel ref mixing weights
        self.out_head = nn.Conv2d(ch, 6, kernel_size=3, padding=1)

    def forward(
        self,
        current_roi: torch.Tensor,
        ref_closed_roi: torch.Tensor,
        ref_open_roi: torch.Tensor,
        target_viseme_id: torch.Tensor,
        target_aperture: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if target_aperture.dim() == 1:
            target_aperture = target_aperture.unsqueeze(-1)
        x_in = torch.cat([current_roi, ref_closed_roi, ref_open_roi], dim=1)  # [B, 9, H, W]

        e1 = self.enc1(x_in)           # [B, ch, H, W]
        e2 = self.enc2(e1)             # [B, 2*ch, H/2, W/2]
        e3 = self.enc3(e2)             # [B, 2*ch, H/4, W/4]

        cond = self.viseme_emb(target_viseme_id) + self.aperture_proj(target_aperture.float())
        gamma, beta = self.cond_film(F.silu(cond)).chunk(2, dim=-1)
        bottleneck = e3 * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]

        u2 = F.interpolate(bottleneck, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        raw_out = self.out_head(d1)
        rgb_residual = torch.tanh(raw_out[:, :3]) * 0.35
        blend_mask = torch.sigmoid(raw_out[:, 3:4])
        ref_weights = torch.softmax(raw_out[:, 4:6], dim=1)

        # Palette-preserving cel prior from the character's own closed/open drawings + fine viseme detail!
        cel_prior = ref_weights[:, 0:1] * ref_closed_roi + ref_weights[:, 1:2] * ref_open_roi
        synthesized_mouth = (cel_prior + rgb_residual).clamp(0.0, 1.0)
        retargeted = (1.0 - blend_mask) * current_roi + blend_mask * synthesized_mouth

        return {
            "retargeted_roi": retargeted,
            "blend_mask": blend_mask,
            "synthesized_mouth": synthesized_mouth,
        }


def sobel_edge_loss(pred_img: torch.Tensor, target_img: torch.Tensor) -> torch.Tensor:
    """Preserves razor-sharp 2D anime ink lines without Gaussian blur artifacts."""
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=pred_img.device).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    pred_gray = pred_img.mean(dim=1, keepdim=True)
    tgt_gray = target_img.mean(dim=1, keepdim=True)
    gx_p = F.conv2d(pred_gray, kx, padding=1)
    gy_p = F.conv2d(pred_gray, ky, padding=1)
    gx_t = F.conv2d(tgt_gray, kx, padding=1)
    gy_t = F.conv2d(tgt_gray, ky, padding=1)
    return F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)
