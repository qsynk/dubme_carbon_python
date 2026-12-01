"""
Module 1: Disentangled Seiyuu Timbre & Emotion Encoder + Persistent CharacterVoiceVault
=======================================================================================
1. Extracts orthogonal Speaker Timbre Embeddings (e_spk) and Acting Emotion/Style Embeddings (e_emo)
   from original Japanese vocals so shouting/crying expression transfers cleanly WITHOUT distorting
   the character's persistent vocal identity.
2. CharacterVoiceVault remembers every voice used earlier across scenes & episodes via confidence-weighted
   EMA centroids, per-emotion style prototypes, automatic cosine re-identification, and reusable voice locking.
   Saves/loads cleanly to JSON + Safetensors for both Python and Rust inference!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from dubme_carbon.config import SpeakerVaultConfig
from dubme_carbon.models.blocks import AttentiveStatsPooling, ConvNeXt1DBlock


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return -ctx.scale * grad_output, None


def grad_reverse(x: torch.Tensor, scale: float = 0.25) -> torch.Tensor:
    return _GradReverseFn.apply(x, scale)


class SeiyuuTimbreEmotionEncoder(nn.Module):
    """
    Dual-stream disentangled encoder over 80-band Log-Mel spectrograms [B, 80, T].
    Outputs:
      - e_spk: L2-normalized persistent vocal tract identity [B, speaker_dim]
      - e_emo: Global expressive emotion embedding [B, emotion_dim]
      - emo_logits: 8-class anime emotion archetype logits [B, 8]
      - adv_emo_from_spk: Adversarial emotion classifier head on e_spk (drives timbre-emotion disentanglement!)
      - prosody_frames: Frame-level micro-prosody style features [B, emotion_dim, T]
    """

    def __init__(self, cfg: SpeakerVaultConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Timbre branch: multi-scale ConvNeXt + Attentive Statistics Pooling
        self.spk_in = nn.Conv1d(cfg.mel_channels, cfg.hidden_dim, kernel_size=5, padding=2)
        self.spk_blocks = nn.ModuleList(
            [
                ConvNeXt1DBlock(
                    dim=cfg.hidden_dim,
                    intermediate_dim=cfg.hidden_dim * 2,
                    kernel_size=5,
                    dilation=2 ** (i % 3),
                )
                for i in range(cfg.num_layers)
            ]
        )
        self.spk_pool = AttentiveStatsPooling(cfg.hidden_dim)
        self.spk_proj = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, cfg.speaker_dim),
        )
        # Direct physical vocal-tract formant stats (mean + std over active voiced frames of 80-mel)
        # Ensures immediate zero-shot voice differentiation & rapid speaker cloning convergence!
        self.spk_formant_skip = nn.Linear(cfg.mel_channels * 2, cfg.speaker_dim)

        # Emotion & Micro-Prosody branch: captures dynamic pitch/energy bursts, sighs, battle cries
        # Uses instance norm over frequency/channels to strip static vocal-tract timbre!
        self.emo_in = nn.Conv1d(cfg.mel_channels, cfg.hidden_dim, kernel_size=3, padding=1)
        self.emo_in_norm = nn.InstanceNorm1d(cfg.hidden_dim, affine=True)
        self.emo_blocks = nn.ModuleList(
            [
                ConvNeXt1DBlock(
                    dim=cfg.hidden_dim,
                    intermediate_dim=cfg.hidden_dim * 2,
                    kernel_size=7,
                    dilation=1,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.emo_frame_proj = nn.Conv1d(cfg.hidden_dim, cfg.emotion_dim, kernel_size=1)
        self.emo_pool = AttentiveStatsPooling(cfg.emotion_dim)

        # Learnable Anime Archetype Emotion Bank (Global Style Tokens cross-attention)
        self.archetype_bank = nn.Parameter(
            torch.randn(cfg.num_emotion_archetypes, cfg.emotion_dim) * 0.05
        )
        self.emo_query_proj = nn.Linear(cfg.emotion_dim * 2, cfg.emotion_dim)
        self.emo_classifier = nn.Linear(cfg.emotion_dim, cfg.num_emotion_archetypes)

        # Adversarial emotion discriminator on grad_reverse(e_spk) + orthogonality projector
        self.adv_spk_to_emo = nn.Sequential(
            nn.Linear(cfg.speaker_dim, cfg.speaker_dim),
            nn.SiLU(),
            nn.Linear(cfg.speaker_dim, cfg.num_emotion_archetypes),
        )
        self.orth_spk = nn.Linear(cfg.speaker_dim, min(cfg.speaker_dim, cfg.emotion_dim), bias=False)
        self.orth_emo = nn.Linear(cfg.emotion_dim, min(cfg.speaker_dim, cfg.emotion_dim), bias=False)

    def forward(
        self, mel: torch.Tensor, mel_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        mel: [B, 80, T], mel_mask: optional [B, 1, T]
        """
        # 1. Timbre stream + Voiced Vocal-Tract Formant Anchor
        valid = mel_mask if mel_mask is not None else torch.ones((mel.shape[0], 1, mel.shape[-1]), device=mel.device, dtype=mel.dtype)
        frame_energy = mel.mean(dim=1, keepdim=True)  # [B, 1, T]
        energy_thresh = frame_energy.mean(dim=-1, keepdim=True) - 0.5
        voiced_weights = torch.sigmoid((frame_energy - energy_thresh) * 2.0) * valid
        w_sum = voiced_weights.sum(dim=-1).clamp(min=1e-5)  # [B, 1]
        mel_mean = (mel * voiced_weights).sum(dim=-1) / w_sum
        mel_var = ((mel - mel_mean.unsqueeze(-1)).pow(2) * voiced_weights).sum(dim=-1) / w_sum
        mel_std = torch.sqrt(mel_var.clamp(min=1e-5))
        mel_mean_centered = mel_mean - mel_mean.mean(dim=-1, keepdim=True)
        formant_vec = self.spk_formant_skip(torch.cat([mel_mean_centered, mel_std], dim=-1))

        h_s = F.gelu(self.spk_in(mel)) * valid
        for blk in self.spk_blocks:
            h_s = blk(h_s, valid)
        spk_stats, _ = self.spk_pool(h_s, valid)
        e_spk = F.normalize(self.spk_proj(spk_stats) + formant_vec, p=2, dim=-1)

        # 2. Emotion & prosody stream (instance-normalized to strip static speaker identity)
        h_e = self.emo_in(mel)
        if h_e.shape[-1] > 2:
            h_e = self.emo_in_norm(h_e)
        h_e = F.gelu(h_e)
        if mel_mask is not None:
            h_e = h_e * mel_mask
        for blk in self.emo_blocks:
            h_e = blk(h_e, mel_mask)
        prosody_frames = self.emo_frame_proj(h_e)  # [B, emotion_dim, T]
        emo_stats, _ = self.emo_pool(prosody_frames, mel_mask)
        emo_raw = self.emo_query_proj(emo_stats)  # [B, emotion_dim]

        # Attend over Anime Emotion Archetype Bank for crisp acting style control
        attn_scores = torch.matmul(emo_raw, self.archetype_bank.t()) / math.sqrt(float(self.cfg.emotion_dim))
        attn_weights = torch.softmax(attn_scores, dim=-1)
        archetype_mix = torch.matmul(attn_weights, self.archetype_bank)
        e_emo = F.layer_norm(emo_raw + archetype_mix, (self.cfg.emotion_dim,))
        emo_logits = self.emo_classifier(e_emo)

        # 3. Disentanglement signals
        adv_logits = self.adv_spk_to_emo(grad_reverse(e_spk, scale=0.3))
        s_proj = F.normalize(self.orth_spk(e_spk), p=2, dim=-1)
        m_proj = F.normalize(self.orth_emo(e_emo), p=2, dim=-1)
        orth_loss = torch.mean(torch.sum(s_proj * m_proj, dim=-1).pow(2))

        return {
            "e_spk": e_spk,
            "e_emo": e_emo,
            "emo_logits": emo_logits,
            "adv_emo_logits": adv_logits,
            "prosody_frames": prosody_frames,
            "orth_loss": orth_loss,
        }


import math  # placed cleanly for module scope


@dataclass
class CharacterProfile:
    character_id: str
    display_name: str
    centroid: torch.Tensor  # [speaker_dim] L2-normalized
    utterance_count: int = 1
    locked: bool = False
    base_f0_hz: float = 185.0
    emotion_prototypes: Dict[str, torch.Tensor] = field(default_factory=dict)


class CharacterVoiceVault:
    """
    Persistent, Reusable Voice Memory Bank for Multi-Episode Anime Dubbing.
    - Remembers voices used earlier in the episode/season and reuses the exact vocal identity!
    - Supports locking studio-curated voices so they can be reused across totally different projects.
    - Saves/exports to JSON + Safetensors so Rust inference shares the exact same Voice Vault!
    """

    def __init__(
        self,
        speaker_dim: int = 128,
        ema_momentum: float = 0.85,
        similarity_threshold: float = 0.76,
    ) -> None:
        self.speaker_dim = speaker_dim
        self.ema_momentum = ema_momentum
        self.similarity_threshold = similarity_threshold
        self.profiles: Dict[str, CharacterProfile] = {}

    def register_or_update(
        self,
        character_id: str,
        e_spk: torch.Tensor,
        display_name: Optional[str] = None,
        emotion_tag: Optional[str] = None,
        e_emo: Optional[torch.Tensor] = None,
        f0_hz: Optional[float] = None,
        lock_voice: bool = False,
    ) -> CharacterProfile:
        vec = F.normalize(e_spk.detach().cpu().float().view(-1), p=2, dim=0)
        if character_id not in self.profiles:
            prof = CharacterProfile(
                character_id=character_id,
                display_name=display_name or character_id,
                centroid=vec.clone(),
                utterance_count=1,
                locked=lock_voice,
                base_f0_hz=float(f0_hz) if f0_hz and f0_hz > 40.0 else 185.0,
            )
            if emotion_tag and e_emo is not None:
                prof.emotion_prototypes[emotion_tag] = e_emo.detach().cpu().float().view(-1)
            self.profiles[character_id] = prof
            return prof

        prof = self.profiles[character_id]
        if not prof.locked:
            blended = self.ema_momentum * prof.centroid + (1.0 - self.ema_momentum) * vec
            prof.centroid = F.normalize(blended, p=2, dim=0)
            if f0_hz and f0_hz > 40.0:
                prof.base_f0_hz = 0.85 * prof.base_f0_hz + 0.15 * float(f0_hz)
        prof.utterance_count += 1
        if lock_voice:
            prof.locked = True
        if emotion_tag and e_emo is not None:
            emo_vec = e_emo.detach().cpu().float().view(-1)
            if emotion_tag in prof.emotion_prototypes:
                prof.emotion_prototypes[emotion_tag] = (
                    0.8 * prof.emotion_prototypes[emotion_tag] + 0.2 * emo_vec
                )
            else:
                prof.emotion_prototypes[emotion_tag] = emo_vec
        return prof

    def match_or_remember(
        self,
        e_spk: torch.Tensor,
        hint_character_id: Optional[str] = None,
        emotion_tag: Optional[str] = None,
        e_emo: Optional[torch.Tensor] = None,
        f0_hz: Optional[float] = None,
    ) -> Tuple[str, torch.Tensor, float]:
        """
        Look up an existing character voice from memory or auto-create a persistent voice slot.
        Returns: (matched_character_id, canonical_speaker_embedding, cosine_similarity)
        """
        query = F.normalize(e_spk.detach().cpu().float().view(-1), p=2, dim=0)

        # If explicit character ID is provided and already in vault, reuse & refine!
        if hint_character_id and hint_character_id in self.profiles:
            prof = self.profiles[hint_character_id]
            sim = float(torch.dot(query, prof.centroid).item())
            self.register_or_update(
                hint_character_id, query, emotion_tag=emotion_tag, e_emo=e_emo, f0_hz=f0_hz
            )
            return hint_character_id, self.profiles[hint_character_id].centroid.to(e_spk.device), sim

        # Otherwise search all remembered voices by joint vocal-tract cosine + F0 register confirmation!
        best_id: Optional[str] = None
        best_score: float = -1.0
        best_raw_sim: float = -1.0
        for cid, prof in self.profiles.items():
            sim = float(torch.dot(query, prof.centroid).item())
            if f0_hz is not None and f0_hz > 45.0 and prof.base_f0_hz > 45.0:
                f0_log_diff = abs(math.log(float(f0_hz) / float(prof.base_f0_hz)))
                score = sim + 0.08 - 0.30 * f0_log_diff
            else:
                score = sim
            if score > best_score:
                best_score = score
                best_raw_sim = sim
                best_id = cid

        if best_id is not None and best_score >= self.similarity_threshold and hint_character_id is None:
            self.register_or_update(best_id, query, emotion_tag=emotion_tag, e_emo=e_emo, f0_hz=f0_hz)
            return best_id, self.profiles[best_id].centroid.to(e_spk.device), best_raw_sim

        new_id = hint_character_id or f"char_{len(self.profiles) + 1:03d}"
        prof = self.register_or_update(new_id, query, emotion_tag=emotion_tag, e_emo=e_emo, f0_hz=f0_hz)
        return new_id, prof.centroid.to(e_spk.device), 1.0

    def save(self, directory: str | Path) -> None:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta: Dict[str, dict] = {
            "speaker_dim": self.speaker_dim,
            "ema_momentum": self.ema_momentum,
            "similarity_threshold": self.similarity_threshold,
            "characters": {},
        }
        tensors: Dict[str, torch.Tensor] = {}
        for cid, prof in self.profiles.items():
            meta["characters"][cid] = {
                "display_name": prof.display_name,
                "utterance_count": prof.utterance_count,
                "locked": prof.locked,
                "base_f0_hz": prof.base_f0_hz,
                "emotions": list(prof.emotion_prototypes.keys()),
            }
            tensors[f"spk.{cid}"] = prof.centroid.contiguous()
            for etag, evec in prof.emotion_prototypes.items():
                tensors[f"emo.{cid}.{etag}"] = evec.contiguous()

        with (out_dir / "vault_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        if tensors:
            save_file(tensors, str(out_dir / "vault_embeddings.safetensors"))

    @classmethod
    def load(cls, directory: str | Path) -> "CharacterVoiceVault":
        in_dir = Path(directory)
        with (in_dir / "vault_meta.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        vault = cls(
            speaker_dim=meta["speaker_dim"],
            ema_momentum=meta["ema_momentum"],
            similarity_threshold=meta["similarity_threshold"],
        )
        emb_path = in_dir / "vault_embeddings.safetensors"
        tensors = load_file(str(emb_path)) if emb_path.exists() else {}
        for cid, cmeta in meta.get("characters", {}).items():
            centroid = tensors.get(f"spk.{cid}", torch.zeros(vault.speaker_dim))
            emos = {}
            for etag in cmeta.get("emotions", []):
                key = f"emo.{cid}.{etag}"
                if key in tensors:
                    emos[etag] = tensors[key]
            vault.profiles[cid] = CharacterProfile(
                character_id=cid,
                display_name=cmeta["display_name"],
                centroid=centroid,
                utterance_count=cmeta["utterance_count"],
                locked=cmeta["locked"],
                base_f0_hz=cmeta.get("base_f0_hz", 185.0),
                emotion_prototypes=emos,
            )
        return vault
