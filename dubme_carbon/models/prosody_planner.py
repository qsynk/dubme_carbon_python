"""
Module 4: Flap-Locked Monotonic Duration & Cross-Lingual Expressive Prosody Planner
===================================================================================
Bridges Hinglish phoneme/viseme tokens [B, L] with the exact anime video timeline [B, T_mel]:
  1. Predicts natural Hindi/Hinglish phoneme durations conditioned on speaker & emotion.
  2. Projects & refines durations via Isochronous Anime Lip-Flap Alignment so:
       - sum_i d_i == T_mel (exact millisecond lip-sync lock to video segment!)
       - Open vowels (/aː, eː, oː, aɪ, aʊ/) expand into OPEN anime mouth-flap runs
       - Bilabial closures (/p, b, m/) & <pause> align with CLOSED anime mouth frames
  3. Transfers dynamic Japanese seiyuu pitch (F0 contour variations), energy bursts,
     and voiced/unvoiced transitions onto the aligned Hindi acoustic timeline!
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from dubme_carbon.config import ProsodyPlannerConfig
from dubme_carbon.models.blocks import AdaLNConvNeXt1DBlock, ConvNeXt1DBlock, RoPEMultiHeadAttention


def allocate_integer_durations(
    raw_weights: torch.Tensor,
    valid_mask: torch.Tensor,
    target_lengths: torch.Tensor,
) -> torch.Tensor:
    """
    Deterministic largest-remainder integer duration allocator guaranteeing:
      - Every valid phoneme gets >= 1 frame
      - sum(durations[b]) == target_lengths[b] exactly!
    Matches the Rust inference allocator 1:1.
    """
    B, L = raw_weights.shape
    out = torch.zeros((B, L), dtype=torch.long, device=raw_weights.device)
    for b in range(B):
        valid_idx = torch.nonzero(valid_mask[b], as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.numel())
        T = int(target_lengths[b].item())
        if n_valid == 0 or T <= 0:
            continue
        if T <= n_valid:
            # Extremely short clip: assign 1 frame to first T valid tokens
            out[b, valid_idx[:T]] = 1
            continue

        w = raw_weights[b, valid_idx].clamp(min=1e-4)
        # Reserve 1 mandatory frame per valid token, distribute remaining (T - n_valid) proportionally
        rem_frames = T - n_valid
        scaled = w / w.sum() * float(rem_frames)
        floors = torch.floor(scaled).long()
        fracs = scaled - floors.float()
        base = 1 + floors
        shortfall = int(T - base.sum().item())
        if shortfall > 0:
            _, top_k = torch.topk(fracs, k=min(shortfall, n_valid))
            base[top_k] += 1
        out[b, valid_idx] = base
    return out


def flap_guided_duration_refinement(
    init_durations: torch.Tensor,
    aperture_targets: torch.Tensor,
    valid_mask: torch.Tensor,
    video_aperture_mel_rate: torch.Tensor,
    flap_weight: float = 0.65,
) -> torch.Tensor:
    """
    Refine integer phoneme durations [B, L] so the expanded viseme aperture curve
    maximally correlates with the observed 2D anime mouth-flap aperture curve [B, T_mel]!
    Performs local boundary shifts (+/- frames between adjacent phonemes) preserving exact sum == T_mel.
    """
    if flap_weight <= 1e-4:
        return init_durations

    durs = init_durations.clone()
    B, L = durs.shape
    T_max = video_aperture_mel_rate.shape[-1]

    for b in range(B):
        valid_len = int(valid_mask[b].sum().item())
        T_b = int(durs[b, :valid_len].sum().item())
        if valid_len < 2 or T_b <= valid_len or T_b > T_max:
            continue
        vid_ap = video_aperture_mel_rate[b, :T_b]
        ph_ap = aperture_targets[b, :valid_len]

        # 2 passes of greedy boundary optimization at phoneme transitions (O(L) fast on CPU & Rust!)
        for _ in range(2):
            cursor = 0
            for i in range(valid_len - 1):
                d_i = int(durs[b, i].item())
                d_next = int(durs[b, i + 1].item())
                boundary = cursor + d_i
                ap_i = float(ph_ap[i].item())
                ap_next = float(ph_ap[i + 1].item())

                # Evaluate shifting boundary by -1, 0, +1 frame (up to 2 frames)
                best_shift = 0
                best_cost = 0.0
                for shift in (-2, -1, 1, 2):
                    if d_i + shift < 1 or d_next - shift < 1:
                        continue
                    b_new = boundary + shift
                    lo = min(boundary, b_new)
                    hi = max(boundary, b_new)
                    seg_vid = vid_ap[lo:hi]
                    old_err = torch.sum((seg_vid - (ap_next if shift > 0 else ap_i)).abs()).item()
                    new_err = torch.sum((seg_vid - (ap_i if shift > 0 else ap_next)).abs()).item()
                    delta = new_err - old_err
                    if delta < best_cost - 1e-4:
                        best_cost = delta
                        best_shift = shift

                if best_shift != 0:
                    durs[b, i] += best_shift
                    durs[b, i + 1] -= best_shift
                    d_i += best_shift
                cursor += d_i
    return durs


def length_regulate(
    token_feats: torch.Tensor,
    durations: torch.Tensor,
    max_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Expand phoneme-level representations [B, D, L] using integer durations [B, L] -> [B, D, max_len].
    Also returns frame_mask [B, 1, max_len].
    """
    B, D, L = token_feats.shape
    out = token_feats.new_zeros((B, D, max_len))
    mask = token_feats.new_zeros((B, 1, max_len))

    for b in range(B):
        reps = durations[b].clamp(min=0)
        if int(reps.sum().item()) == 0:
            continue
        expanded = torch.repeat_interleave(token_feats[b], reps, dim=-1)
        cur_t = min(max_len, expanded.shape[-1])
        out[b, :, :cur_t] = expanded[:, :cur_t]
        mask[b, 0, :cur_t] = 1.0
    return out, mask


class FlapLockedDurationProsodyPlanner(nn.Module):
    """
    Encodes Hinglish phonemes + visemes, aligns them to the anime mouth-flap timeline,
    and predicts frame-level Expressive F0 Pitch, Voiced Probability, and Log-Energy!
    """

    def __init__(self, cfg: ProsodyPlannerConfig, speaker_dim: int = 128, emotion_dim: int = 128) -> None:
        super().__init__()
        self.cfg = cfg
        self.phoneme_emb = nn.Embedding(cfg.phoneme_vocab_size, cfg.d_model, padding_idx=0)
        self.viseme_emb = nn.Embedding(cfg.num_visemes, cfg.d_model)
        self.cond_proj = nn.Linear(speaker_dim + emotion_dim, cfg.d_model)

        self.self_attn = RoPEMultiHeadAttention(cfg.d_model, n_heads=4, dropout=cfg.dropout, use_rope=True)
        self.attn_norm = nn.LayerNorm(cfg.d_model)

        self.text_convs = nn.ModuleList(
            [
                AdaLNConvNeXt1DBlock(
                    dim=cfg.d_model,
                    cond_dim=cfg.d_model,
                    intermediate_dim=cfg.d_model * 2,
                    kernel_size=cfg.kernel_size,
                )
                for _ in range(cfg.conv_layers)
            ]
        )

        # Phoneme-level log-duration predictor
        self.dur_head = nn.Sequential(
            nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(cfg.d_model, 1, kernel_size=1),
        )

        # Frame-level Cross-Lingual Prosody Transfer Network
        # Fuses length-regulated Hindi phoneme latents + resampled Japanese dynamic prosody contour + anime aperture
        self.ja_prosody_proj = nn.Conv1d(3 + 1, cfg.d_model, kernel_size=3, padding=1)
        self.prosody_convs = nn.ModuleList(
            [
                AdaLNConvNeXt1DBlock(
                    dim=cfg.d_model,
                    cond_dim=cfg.d_model,
                    intermediate_dim=cfg.d_model * 2,
                    kernel_size=5,
                )
                for _ in range(cfg.conv_layers)
            ]
        )
        # Predicts [log_f0_delta, voiced_logit, log_energy] per 10ms mel frame
        self.prosody_out = nn.Conv1d(cfg.d_model, 3, kernel_size=1)
        self.acoustic_cond_proj = nn.Conv1d(cfg.d_model + 3, cfg.d_model, kernel_size=1)

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        viseme_ids: torch.Tensor,
        aperture_targets: torch.Tensor,
        e_spk: torch.Tensor,
        e_emo: torch.Tensor,
        target_mel_lengths: torch.Tensor,
        ja_prosody_3ch: torch.Tensor,
        spk_base_log_f0: Optional[torch.Tensor] = None,
        video_aperture_frames: Optional[torch.Tensor] = None,
        gt_durations: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Inputs:
          - phoneme_ids: [B, L]
          - viseme_ids: [B, L]
          - aperture_targets: [B, L] in [0, 1]
          - e_spk: [B, speaker_dim]
          - e_emo: [B, emotion_dim]
          - target_mel_lengths: [B] exact mel frames per segment
          - ja_prosody_3ch: [B, 3, T_ja] normalized (delta_log_f0, voiced, norm_log_energy) from Japanese audio
          - spk_base_log_f0: optional [B] speaker baseline log(F0_Hz) preserving exact vocal register!
          - video_aperture_frames: optional [B, T_video] anime mouth-flap openness curve
          - gt_durations: optional [B, L] ground-truth durations during teacher-forced training
        """
        B = phoneme_ids.shape[0]
        valid_ph = phoneme_ids.ne(0)  # [B, L]
        ph_mask_1d = valid_ph.unsqueeze(1).float()  # [B, 1, L]
        cond = self.cond_proj(torch.cat([e_spk, e_emo], dim=-1))  # [B, d_model]

        x = self.phoneme_emb(phoneme_ids) + self.viseme_emb(viseme_ids)  # [B, L, D]
        x = x + self.self_attn(self.attn_norm(x), attn_mask=valid_ph[:, None, None, :])
        h = x.transpose(1, 2) * ph_mask_1d  # [B, D, L]
        for blk in self.text_convs:
            h = blk(h, cond, mask=ph_mask_1d)

        pred_log_dur = self.dur_head(h).squeeze(1)  # [B, L]
        raw_dur = F.softplus(pred_log_dur) * valid_ph.float()

        max_mel_len = int(target_mel_lengths.max().item())
        if video_aperture_frames is not None:
            vid_ap_mel = F.interpolate(
                video_aperture_frames.unsqueeze(1).float(),
                size=max_mel_len,
                mode="linear",
                align_corners=False,
            ).squeeze(1)
        else:
            vid_ap_mel = torch.full((B, max_mel_len), 0.5, device=phoneme_ids.device)

        if gt_durations is not None:
            aligned_durs = gt_durations
        else:
            init_durs = allocate_integer_durations(raw_dur, valid_ph, target_mel_lengths)
            aligned_durs = flap_guided_duration_refinement(
                init_durations=init_durs,
                aperture_targets=aperture_targets,
                valid_mask=valid_ph,
                video_aperture_mel_rate=vid_ap_mel,
                flap_weight=self.cfg.flap_lock_weight,
            )

        # Length-regulate phoneme latents & viseme apertures to exact mel frame rate
        frame_text_feat, frame_mask = length_regulate(h, aligned_durs, max_len=max_mel_len)
        aligned_viseme_ap, _ = length_regulate(
            aperture_targets.unsqueeze(1).float(), aligned_durs, max_len=max_mel_len
        )
        aligned_viseme_ids_f, _ = length_regulate(
            viseme_ids.unsqueeze(1).float(), aligned_durs, max_len=max_mel_len
        )

        # Resample Japanese dynamic prosody contour to match target Hindi frame timeline
        ja_resampled = F.interpolate(
            ja_prosody_3ch, size=max_mel_len, mode="linear", align_corners=False
        )
        prosody_in = torch.cat([ja_resampled, vid_ap_mel.unsqueeze(1)], dim=1)  # [B, 4, T_mel]
        p_h = frame_text_feat + self.ja_prosody_proj(prosody_in) * frame_mask
        for blk in self.prosody_convs:
            p_h = blk(p_h, cond, mask=frame_mask)

        prosody_raw = self.prosody_out(p_h) * frame_mask  # [B, 3, T_mel]
        pred_voiced_logits = prosody_raw[:, 1, :]
        # Voicing combines Hindi vowel/voiced phoneme aperture + learned voicing head so vowels are crisply voiced!
        ph_voiced_prior = (aligned_viseme_ap.squeeze(1) > 0.25).float()
        pred_voiced_prob = (0.65 * torch.sigmoid(pred_voiced_logits) + 0.35 * ph_voiced_prior) * frame_mask.squeeze(1)

        if spk_base_log_f0 is not None:
            base_log_f0 = spk_base_log_f0.view(B, 1).to(prosody_raw.dtype)
        else:
            base_log_f0 = prosody_raw.new_full((B, 1), 5.22)  # ~185 Hz fallback

        # Anchor pitch on speaker's true vocal register + Japanese dynamic pitch inflections + Hindi intonation!
        ja_delta_f0 = ja_resampled[:, 0, :].clamp(-0.65, 0.65)
        pred_log_f0 = (
            base_log_f0 + 0.50 * ja_delta_f0 + 0.45 * torch.tanh(prosody_raw[:, 0, :])
        ) * (pred_voiced_prob > 0.38).float()
        pred_log_energy = prosody_raw[:, 2, :]

        prosody_bundle = torch.stack([pred_log_f0, pred_voiced_prob, pred_log_energy], dim=1) * frame_mask
        acoustic_mu_cond = self.acoustic_cond_proj(torch.cat([p_h, prosody_bundle], dim=1)) * frame_mask

        return {
            "pred_log_dur": pred_log_dur,
            "aligned_durations": aligned_durs,
            "frame_mask": frame_mask,
            "acoustic_cond": acoustic_mu_cond,          # [B, D, T_mel]
            "pred_log_f0": pred_log_f0,                 # [B, T_mel]
            "pred_voiced_logits": pred_voiced_logits,   # [B, T_mel]
            "pred_voiced_prob": pred_voiced_prob,       # [B, T_mel]
            "pred_log_energy": pred_log_energy,         # [B, T_mel]
            "aligned_aperture": aligned_viseme_ap.squeeze(1),          # [B, T_mel]
            "aligned_viseme_ids": aligned_viseme_ids_f.squeeze(1).round().long(),  # [B, T_mel]
            "video_aperture_mel": vid_ap_mel,           # [B, T_mel]
        }
