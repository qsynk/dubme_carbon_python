"""
Module 6: CarbonVocos — Speaker-Conditioned NSF-Fourier ConvNeXt Neural Vocoder
===============================================================================
Upgraded for High-Fidelity Zero-Shot / Persistent Voice Cloning & Multi-Voice Differentiation:
  1. AdaLN-Zero Speaker Timbre Conditioning (`e_spk`) in EVERY ConvNeXt spectral block:
     Shapes fine 481-bin STFT harmonic amplitudes & glottal phase texture per character voice!
  2. Neural Source-Filter (NSF) Sample-Level Glottal Harmonic Source + Formant Spectral Shaping:
     Synthesizes a phase-continuous 24,000 Hz glottal harmonic pulse source locked to the speaker's
     exact F0 contour and filters it by the predicted Mel/STFT vocal-tract formant envelope so:
       - Different speakers have unmistakably distinct pitch registers & vocal-tract timbres!
       - Zero metallic/robotic phase artifacts even on low-step synthesis!
  3. Mirrors `rust_inference/src/acoustic_vocoder.rs` 1:1 for blazing-fast CPU/Low-GPU execution!
"""

from __future__ import annotations

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from dubme_carbon.config import VocosConfig
from dubme_carbon.dsp.audio_mel import AudioDSP
from dubme_carbon.models.blocks import AdaLNConvNeXt1DBlock


class HarmonicPitchExcitation(nn.Module):
    """
    Generates K=8 band-limited harmonic sine/cosine phase features at frame rate
    from predicted log_f0 [B, T] to anchor vocal glottal phase coherence!
    """

    def __init__(self, sample_rate: int = 24000, hop_length: int = 240, num_harmonics: int = 8, out_dim: int = 32) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.num_harmonics = num_harmonics
        self.proj = nn.Conv1d(num_harmonics * 2 + 1, out_dim, kernel_size=3, padding=1)

    def forward(self, log_f0: torch.Tensor) -> torch.Tensor:
        """log_f0: [B, T] -> harmonic excitation features [B, out_dim, T]."""
        voiced = (log_f0 > 1.0).float()
        f0_hz = torch.exp(log_f0.clamp(max=7.0)) * voiced  # [B, T]
        delta_phase = 2.0 * math.pi * f0_hz * (float(self.hop_length) / float(self.sample_rate))
        cum_phase = torch.cumsum(delta_phase, dim=-1)  # [B, T]

        harmonics = torch.arange(1, self.num_harmonics + 1, device=log_f0.device, dtype=log_f0.dtype)
        h_phases = cum_phase.unsqueeze(1) * harmonics[None, :, None]  # [B, K, T]
        nyquist_mask = (f0_hz.unsqueeze(1) * harmonics[None, :, None] < (self.sample_rate * 0.48)).float()
        sin_feat = torch.sin(h_phases) * voiced.unsqueeze(1) * nyquist_mask
        cos_feat = torch.cos(h_phases) * voiced.unsqueeze(1) * nyquist_mask
        raw = torch.cat([sin_feat, cos_feat, voiced.unsqueeze(1)], dim=1)  # [B, 2K+1, T]
        return F.silu(self.proj(raw))


def synthesize_nsf_glottal_source(
    log_f0: torch.Tensor,
    target_samples: int,
    sample_rate: int = 24000,
    num_harmonics: int = 10,
) -> torch.Tensor:
    """
    Deterministic sample-continuous Neural Source-Filter (NSF) glottal harmonic pulse train [B, N].
    Locks fundamental F0 + natural 1/k glottal roll-off harmonics at 24kHz sample rate!
    Matches Rust `synthesize_nsf_glottal_source` 1:1.
    """
    B, T = log_f0.shape
    voiced_frame = (log_f0 > 1.0).float()
    f0_frame = torch.exp(log_f0.clamp(max=7.0)) * voiced_frame  # [B, T]

    f0_upsampled = F.interpolate(
        f0_frame.unsqueeze(1), size=target_samples, mode="linear", align_corners=False
    ).squeeze(1)  # [B, N]
    voiced_up = F.interpolate(
        voiced_frame.unsqueeze(1), size=target_samples, mode="linear", align_corners=False
    ).squeeze(1)

    phase_inc = 2.0 * math.pi * f0_upsampled / float(sample_rate)
    inst_phase = torch.cumsum(phase_inc, dim=-1)  # [B, N]

    source = torch.zeros_like(inst_phase)
    for k in range(1, num_harmonics + 1):
        nyq = (f0_upsampled * float(k) < (sample_rate * 0.46)).float()
        amp = 0.50 if k == 1 else (0.26 / float(k))
        source = source + amp * torch.sin(float(k) * inst_phase) * nyq
    return source * voiced_up


class CarbonVocos(nn.Module):
    """
    Speaker-Conditioned NSF-Fourier ConvNeXt Neural Vocoder (Mel + F0 + e_spk -> 24kHz Studio Waveform).
    Combines:
      1. AdaLN-Zero Speaker Timbre Conditioning (`e_spk`) across all ConvNeXt spectral layers
      2. Source-Filter Spectral Envelope Filtering of a phase-continuous 24kHz NSF Glottal Source
         + Neural Complex Residual so voiced pitch, vocal-tract formants, and unvoiced consonants
         are crisp, realistic, and faithful to each cloned speaker!
    """

    def __init__(self, cfg: VocosConfig, dsp: Optional[AudioDSP] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.dsp = dsp or AudioDSP()
        self.n_freqs = cfg.n_fft // 2 + 1

        harm_dim = 32 if cfg.use_harmonic_excitation else 0
        self.harmonic_exc = (
            HarmonicPitchExcitation(hop_length=cfg.hop_length, out_dim=harm_dim)
            if cfg.use_harmonic_excitation
            else None
        )

        self.embed = nn.Conv1d(cfg.mel_dim + harm_dim, cfg.hidden_dim, kernel_size=7, padding=3)
        self.norm_in = nn.LayerNorm(cfg.hidden_dim, eps=1e-6)
        self.backbone = nn.ModuleList(
            [
                AdaLNConvNeXt1DBlock(
                    dim=cfg.hidden_dim,
                    cond_dim=cfg.speaker_cond_dim,
                    intermediate_dim=cfg.intermediate_dim,
                    kernel_size=7,
                    dilation=1,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(cfg.hidden_dim, eps=1e-6)
        # Predicts [log_filter_gain (n_freqs), residual_phase_angle (n_freqs)] + learnable source mix gate
        self.head = nn.Linear(cfg.hidden_dim, self.n_freqs * 2)
        self.nsf_gate = nn.Parameter(torch.tensor(1.10))

        with torch.no_grad():
            nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
            freq_tilt = torch.linspace(0.0, -6.5, self.n_freqs)
            self.head.bias[: self.n_freqs].copy_(freq_tilt)

    def forward(
        self,
        mel: torch.Tensor,
        log_f0: Optional[torch.Tensor] = None,
        e_spk: Optional[torch.Tensor] = None,
        target_samples: Optional[int] = None,
    ) -> torch.Tensor:
        """Synthesize speaker-cloned 24kHz studio audio waveform [B, N_samples]."""
        B, _, T = mel.shape
        device = mel.device
        out_len = target_samples if target_samples is not None else max(self.cfg.hop_length, (T - 1) * self.cfg.hop_length)

        if log_f0 is None:
            log_f0 = torch.zeros((B, T), device=device, dtype=mel.dtype)
        if e_spk is None:
            e_spk = torch.zeros((B, self.cfg.speaker_cond_dim), device=device, dtype=mel.dtype)

        if self.harmonic_exc is not None:
            h_exc = self.harmonic_exc(log_f0)
            x_in = torch.cat([mel, h_exc], dim=1)
        else:
            x_in = mel

        x = self.embed(x_in)
        x = self.norm_in(x.transpose(1, 2)).transpose(1, 2)
        for blk in self.backbone:
            x = blk(x, e_spk)
        x = self.norm_out(x.transpose(1, 2))  # [B, T, C]
        spec_params = self.head(x).transpose(1, 2)  # [B, 2*F, T]

        log_mag, phase_raw = spec_params.chunk(2, dim=1)
        mag_env = torch.exp(log_mag.clamp(min=-11.0, max=5.0))
        neural_spec = torch.complex(mag_env * torch.cos(phase_raw), mag_env * torch.sin(phase_raw))

        # Source-Filter Glottal Harmonic Excitation filtered by Speaker-Conditioned Vocal-Tract Envelope!
        glottal_wav = synthesize_nsf_glottal_source(
            log_f0=log_f0,
            target_samples=out_len,
            sample_rate=self.dsp.cfg.sample_rate,
        )
        glottal_spec = self.dsp.stft(glottal_wav)  # [B, F, T_g]
        common_t = min(neural_spec.shape[-1], glottal_spec.shape[-1])

        # Filter glottal harmonics by well-conditioned vocal-tract formant envelope + AdaLN fine harmonic shaper
        mel_inv = torch.matmul(self.dsp.mel_basis.t().to(device), torch.exp(mel[:, :, :common_t]).clamp(max=1e4))
        mel_filter = torch.sqrt((mel_inv / (mel_inv.amax(dim=1, keepdim=True) + 1e-5)).clamp(min=0.20, max=1.44))
        mag_slice = mag_env[:, :, :common_t]
        mag_norm = (mag_slice / (mag_slice.mean(dim=1, keepdim=True) + 1e-5)).clamp(min=0.35, max=2.20)
        filtered_glottal_spec = glottal_spec[:, :, :common_t] * mel_filter * (0.65 + 0.35 * mag_norm)

        voiced_f = (log_f0[:, :common_t] > 1.0).float().unsqueeze(1)
        mix_w = torch.sigmoid(self.nsf_gate)
        ns_slice = neural_spec[:, :, :common_t]
        voiced_spec = mix_w * filtered_glottal_spec + (1.0 - mix_w) * 0.20 * ns_slice
        combined_spec = voiced_f * voiced_spec + (1.0 - voiced_f) * ns_slice

        wav = self.dsp.istft(combined_spec, length=out_len)
        return torch.tanh(wav)
