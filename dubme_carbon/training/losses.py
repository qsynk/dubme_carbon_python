"""
Comprehensive Studio Dubbing & Psychoacoustic Watermarking Loss Suite
=====================================================================
1. MultiResolutionSTFTLoss: Crisp studio vocal harmonics & phase-clean waveform synthesis.
2. SupervisedSpeakerContrastiveLoss: Cross-lingual Japanese <-> Hindi voice identity consistency.
3. BarkPsychoacousticWatermarkLoss: Inaudible vocal signature + cut/SFX-resilient localized detection.
"""

from __future__ import annotations

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-scale STFT spectral convergence + log-magnitude loss for CarbonVocos & CarbonSign."""

    def __init__(
        self,
        fft_sizes: Tuple[int, ...] = (1024, 512, 256),
        hop_sizes: Tuple[int, ...] = (240, 120, 60),
        win_lengths: Tuple[int, ...] = (960, 480, 240),
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths

    def forward(self, pred_wav: torch.Tensor, target_wav: torch.Tensor) -> torch.Tensor:
        common = min(pred_wav.shape[-1], target_wav.shape[-1])
        pred_wav = pred_wav[..., :common]
        target_wav = target_wav[..., :common]

        total = pred_wav.new_tensor(0.0)
        for n_fft, hop, win in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
            if common < n_fft:
                continue
            window = torch.hann_window(win, device=pred_wav.device, dtype=pred_wav.dtype)
            sp_p = torch.stft(pred_wav, n_fft=n_fft, hop_length=hop, win_length=win, window=window, return_complex=True)
            sp_t = torch.stft(
                target_wav, n_fft=n_fft, hop_length=hop, win_length=win, window=window, return_complex=True
            )
            mag_p = sp_p.abs().clamp(min=1e-6)
            mag_t = sp_t.abs().clamp(min=1e-6)

            sc_loss = torch.norm(mag_t - mag_p, p="fro") / (torch.norm(mag_t, p="fro") + 1e-6)
            log_loss = F.l1_loss(torch.log(mag_p), torch.log(mag_t))
            total = total + sc_loss + log_loss
        return total / float(len(self.fft_sizes))


class SupervisedSpeakerContrastiveLoss(nn.Module):
    """
    Aligns Japanese seiyuu timbre embeddings and Hindi studio speaker embeddings for the same
    character while pushing apart distinct characters in the Persistent CharacterVoiceVault!
    """

    def __init__(self, temperature: float = 0.12) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        e_spk_ja: torch.Tensor,
        e_spk_hi: torch.Tensor,
        spk_labels: torch.Tensor,
    ) -> torch.Tensor:
        # Cross-lingual positive alignment (1 - cos)
        pos_align = torch.mean(1.0 - torch.sum(e_spk_ja * e_spk_hi, dim=-1))

        B = e_spk_ja.shape[0]
        if B < 2:
            return pos_align

        all_emb = torch.cat([e_spk_ja, e_spk_hi], dim=0)     # [2B, D]
        all_lbl = torch.cat([spk_labels, spk_labels], dim=0) # [2B]
        sim_mat = torch.matmul(all_emb, all_emb.t()) / self.temperature

        same_mask = all_lbl.unsqueeze(0).eq(all_lbl.unsqueeze(1)).float()
        diff_mask = 1.0 - same_mask
        eye = torch.eye(2 * B, device=all_emb.device)
        pos_mask = same_mask * (1.0 - eye)

        # Explicit inter-speaker repulsion margin: force distinct characters to have cos_sim < 0.10!
        raw_cos = torch.matmul(all_emb, all_emb.t())
        if diff_mask.sum() > 0.0:
            neg_repel = (F.relu(raw_cos - 0.10).pow(2) * diff_mask).sum() / diff_mask.sum().clamp(min=1.0)
        else:
            neg_repel = pos_align.new_tensor(0.0)

        if pos_mask.sum() < 1.0:
            return pos_align + 1.5 * neg_repel

        # Mask self-similarity on diagonal
        logits = sim_mat - 1e4 * eye
        log_prob = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        sup_con = -(pos_mask * log_prob).sum(dim=-1) / pos_mask.sum(dim=-1).clamp(min=1.0)
        return pos_align + 1.5 * neg_repel + 0.35 * sup_con.mean()


class BarkPsychoacousticWatermarkLoss(nn.Module):
    """
    Jointly trains CarbonSign Neural Gain Shaper & Localized Window Calibrator:
      - Perceptual Imperceptibility Loss: multi-res STFT + strict SNR/envelope bound
      - Localized Presence BCE Loss: pinpoints surviving watermarked vocal windows vs cut/unwatermarked windows
      - 40-Bit Signature Decoding BCE Loss: maximizes post-attack bit margin
    """

    def __init__(self) -> None:
        super().__init__()
        self.mr_stft = MultiResolutionSTFTLoss(
            fft_sizes=(960, 480), hop_sizes=(240, 120), win_lengths=(960, 480)
        )

    def forward(
        self,
        clean_wav: torch.Tensor,
        watermarked_wav: torch.Tensor,
        watermark_delta: torch.Tensor,
        vad_envelope: torch.Tensor,
        det_attacked: Dict[str, torch.Tensor],
        det_clean_neg: Dict[str, torch.Tensor],
        gt_win_presence: torch.Tensor,
        bipolar_targets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        stft_qual_loss = self.mr_stft(watermarked_wav, clean_wav)
        excess = F.relu(watermark_delta.abs() - 0.04 * vad_envelope).mean()
        imperceptibility_loss = stft_qual_loss + 5.0 * excess

        W = min(det_attacked["presence_logits"].shape[-1], gt_win_presence.shape[-1])
        pos_targets = gt_win_presence[:, :W] * det_attacked["vad_win"][:, :W]
        loc_attacked = F.binary_cross_entropy_with_logits(
            det_attacked["presence_logits"][:, :W], pos_targets
        )
        neg_logits = det_clean_neg["presence_logits"]
        loc_neg = F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
        localization_loss = loc_attacked + loc_neg

        active_w = (pos_targets > 0.5).float().unsqueeze(-1)  # [B, W, 1]
        target_01 = (bipolar_targets > 0.0).float().unsqueeze(1).expand(-1, W, -1)
        bit_bce = F.binary_cross_entropy_with_logits(
            det_attacked["win_bit_scores"][:, :W, :], target_01, reduction="none"
        )
        bit_loss = (bit_bce * active_w).sum() / (active_w.sum() * 40.0).clamp(min=1.0)

        total = 1.0 * imperceptibility_loss + 1.0 * localization_loss + 1.0 * bit_loss
        return {
            "wm_total_loss": total,
            "wm_imperceptibility_loss": imperceptibility_loss,
            "wm_localization_loss": localization_loss,
            "wm_bit_loss": bit_loss,
        }
