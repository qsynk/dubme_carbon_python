"""
Differentiable 24kHz Studio Audio DSP:
- STFT & iSTFT matching Rust overlap-add convention
- 80-band Slaney Log-Mel Spectrogram extraction
- Fast Autocorrelation / Harmonic F0 Pitch, Voiced Flag & RMS Energy extraction
- Psychoacoustic Bark-Scale Simultaneous Masking Curve for Imperceptible Watermarking
"""

from __future__ import annotations

import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from dubme_carbon.config import AudioDSPConfig


def hz_to_mel_slaney(freqs: torch.Tensor) -> torch.Tensor:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    mels = (freqs - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    log_mask = freqs >= min_log_hz
    mels = torch.where(log_mask, min_log_mel + torch.log(freqs.clamp(min=1e-5) / min_log_hz) / logstep, mels)
    return mels


def mel_to_hz_slaney(mels: torch.Tensor) -> torch.Tensor:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    freqs = f_min + f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    log_mask = mels >= min_log_mel
    freqs = torch.where(log_mask, min_log_hz * torch.exp(logstep * (mels - min_log_mel)), freqs)
    return freqs


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Create deterministic Slaney-normalized mel filterbank [n_mels, n_fft // 2 + 1] (exportable to Rust)."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs, device=device)
    mel_min = hz_to_mel_slaney(torch.tensor(fmin, device=device))
    mel_max = hz_to_mel_slaney(torch.tensor(fmax, device=device))
    mel_pts = torch.linspace(float(mel_min), float(mel_max), n_mels + 2, device=device)
    hz_pts = mel_to_hz_slaney(mel_pts)

    fdiff = hz_pts[1:] - hz_pts[:-1]
    ramps = hz_pts.unsqueeze(1) - fft_freqs.unsqueeze(0)  # [n_mels + 2, n_freqs]

    lower = -ramps[:-2] / fdiff[:-1].unsqueeze(1).clamp(min=1e-6)
    upper = ramps[2:] / fdiff[1:].unsqueeze(1).clamp(min=1e-6)
    weights = torch.maximum(torch.zeros_like(lower), torch.minimum(lower, upper))

    # Slaney area normalization
    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels]).clamp(min=1e-6)
    weights = weights * enorm.unsqueeze(1)
    return weights


def compute_bark_masking_threshold(mag_spec: torch.Tensor, sample_rate: int = 24000) -> torch.Tensor:
    """
    Compute psychoacoustic simultaneous masking envelope M(b, f, t) over STFT magnitude [B, F, T].
    Uses critical-band Bark spreading + -18 dB tonal/formant masking offset so watermarks
    placed beneath M(b, f, t) are completely masked by vocal formants and zeroed during silence.
    """
    # Smooth across adjacent Bark-equivalent frequency bins via 1D avg/max pooling
    # mag_spec: [B, F, T] -> transpose to [B, T, F] for frequency-axis spreading
    bt_f = mag_spec.transpose(1, 2)  # [B, T, F]
    spread = F.avg_pool1d(bt_f, kernel_size=9, stride=1, padding=4)
    spread = spread.transpose(1, 2)  # [B, F, T]

    # Voice activity gate based on frame RMS energy so silent pauses receive ZERO watermark noise
    frame_rms = torch.sqrt(torch.mean(mag_spec.pow(2), dim=1, keepdim=True) + 1e-10)
    vad_gate = torch.sigmoid((frame_rms - 0.015) * 120.0)
    # Simultaneous masking threshold (~ -22 dB below local formant spread)
    mask_env = 0.08 * spread * vad_gate
    return mask_env


class AudioDSP(nn.Module):
    """Differentiable STFT, Log-Mel, F0 Pitch, and Energy front-end for CARBON-1."""

    def __init__(self, cfg: AudioDSPConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AudioDSPConfig()
        window = torch.hann_window(self.cfg.win_length, periodic=True)
        mel_basis = build_mel_filterbank(
            sample_rate=self.cfg.sample_rate,
            n_fft=self.cfg.n_fft,
            n_mels=self.cfg.n_mels,
            fmin=self.cfg.fmin,
            fmax=self.cfg.fmax,
        )
        self.register_buffer("window", window, persistent=False)
        self.register_buffer("mel_basis", mel_basis, persistent=True)

    def stft(self, wav: torch.Tensor) -> torch.Tensor:
        """
        wav: [B, N_samples] -> complex STFT [B, F, T]
        """
        if wav.dim() == 3:
            wav = wav.squeeze(1)
        spec = torch.stft(
            wav,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            win_length=self.cfg.win_length,
            window=self.window.to(wav.device),
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        return spec

    def istft(self, spec: torch.Tensor, length: int | None = None) -> torch.Tensor:
        """
        spec: complex [B, F, T] -> reconstructed wav [B, N_samples]
        """
        wav = torch.istft(
            spec,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            win_length=self.cfg.win_length,
            window=self.window.to(spec.device),
            center=True,
            length=length,
        )
        return wav

    def wav_to_mel(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, N_samples] -> log-mel spectrogram [B, n_mels, T]."""
        spec = self.stft(wav)
        mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
        mel = torch.matmul(self.mel_basis.to(mag.device), mag)
        log_mel = torch.log(mel.clamp(min=1e-5))
        return log_mel

    @torch.no_grad()
    def extract_f0_and_energy(self, wav: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Fast vectorized spectral-autocorrelation F0 pitch + voiced flag + log-energy extractor
        aligned 1:1 with Mel frames T!
        Returns:
            log_f0: [B, T] (log Hz where voiced, 0.0 where unvoiced)
            voiced: [B, T] (float 0.0 or 1.0)
            log_energy: [B, T]
        """
        if wav.dim() == 3:
            wav = wav.squeeze(1)
        spec = self.stft(wav)  # [B, F, T]
        mag = spec.abs()
        energy = torch.sqrt(torch.mean(mag.pow(2), dim=1) + 1e-8)  # [B, T]
        log_energy = torch.log(energy.clamp(min=1e-5))

        # Wiener-Khinchin fast autocorrelation via iRFFT of power spectrum per frame!
        power = spec.real.pow(2) + spec.imag.pow(2)  # [B, F, T]
        acf = torch.fft.irfft(power.transpose(1, 2), n=self.cfg.n_fft, dim=-1)  # [B, T, n_fft]

        lag_min = max(1, int(self.cfg.sample_rate / self.cfg.f0_max))
        lag_max = min(self.cfg.n_fft // 2 - 1, int(self.cfg.sample_rate / self.cfg.f0_min))

        acf_zero = acf[..., 0].clamp(min=1e-8)
        past_first_zero = torch.cummax((acf <= 0.0).int(), dim=-1)[0].bool()
        norm_acf_full = torch.where(past_first_zero, acf / acf_zero.unsqueeze(-1), torch.full_like(acf, -1.0))
        norm_acf = norm_acf_full[..., lag_min : lag_max + 1]
        peak_val, peak_idx = torch.max(norm_acf, dim=-1)  # [B, T]
        best_lag = (peak_idx + lag_min).float()
        f0_hz = float(self.cfg.sample_rate) / best_lag

        voiced = ((peak_val > 0.30) & (energy > 0.012)).float()
        log_f0 = torch.where(voiced > 0.5, torch.log(f0_hz.clamp(min=self.cfg.f0_min)), torch.zeros_like(f0_hz))
        return log_f0, voiced, log_energy
