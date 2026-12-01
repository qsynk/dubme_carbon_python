"""
Anime Song / Opening (OP) / Ending (ED) / Insert-Song Detector
==============================================================
Distinguishes singing & musical theme sections from spoken anime dialogue so:
  1. Inference (`AnimeVideoDubbingPipeline`): Automatically SKIPS dubbing over OP, ED,
     and insert songs — preserving the original untouched Japanese song!
  2. Dataset Ingestion (`EpisodeDualTrackIngestor`): Automatically strips any remaining
     OP/ED/insert songs from full-length episode tracks before slicing training segments!

Acoustic Physics Used:
  - Note Pitch Stability: Singing holds quantized musical notes (low frame-to-frame |d(log_f0)/dt|
    over >= 250ms voiced runs), whereas spoken dialogue glides continuously across pitch!
  - Sustained Voicing Duty Cycle: Songs maintain high continuous harmonic voicing (>75% over
    multi-second windows) vs broken plosive/pause phrasing in speech.
  - Harmonic Spectral Continuity: Low normalized spectral flux across sustained musical notes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import torch
import torch.nn.functional as F

from dubme_carbon.dsp.audio_mel import AudioDSP


@dataclass
class SongDetectionReport:
    is_predominantly_song: bool
    mean_song_probability: float
    song_intervals_sec: List[Tuple[float, float]]
    frame_song_probs: torch.Tensor


class AnimeSongDetector:
    """
    Fast, zero-dependency acoustic Singing / OP / ED / Music detector operating at 24kHz.
    """

    def __init__(
        self,
        dsp: AudioDSP | None = None,
        window_sec: float = 1.6,
        min_song_duration_sec: float = 1.8,
        prob_threshold: float = 0.56,
    ) -> None:
        self.dsp = dsp or AudioDSP()
        self.sr = self.dsp.cfg.sample_rate
        self.hop = self.dsp.cfg.hop_length
        self.hop_sec = float(self.hop) / float(self.sr)
        self.win_frames = max(15, int(round(window_sec / self.hop_sec)))
        self.min_song_frames = max(10, int(round(min_song_duration_sec / self.hop_sec)))
        self.prob_threshold = prob_threshold

    @torch.no_grad()
    def analyze(self, wav_24k: torch.Tensor) -> SongDetectionReport:
        if wav_24k.dim() > 1:
            wav = wav_24k.view(-1)
        else:
            wav = wav_24k

        if wav.numel() < self.dsp.cfg.n_fft * 2:
            return SongDetectionReport(
                is_predominantly_song=False,
                mean_song_probability=0.0,
                song_intervals_sec=[],
                frame_song_probs=torch.zeros(1),
            )

        log_f0, voiced, log_energy = self.dsp.extract_f0_and_energy(wav.unsqueeze(0))
        lf0 = log_f0[0]       # [T]
        v_flag = voiced[0]    # [T]
        lin_env = torch.exp(log_energy[0])
        T = int(lf0.numel())

        # 1. 200ms (20-frame) Musical Note-Hold Stability:
        #    Singing holds quantized notes flat over >=200ms (|lf0[t] - lf0[t-20]| < 0.025 ~= 0.4 semitones),
        #    whereas spoken dialogue glides continuously across pitch (> 0.06 over 200ms)!
        lag = 20
        steady_note = torch.zeros_like(lf0)
        if T > lag:
            df0_200ms = (lf0[lag:] - lf0[:-lag]).abs()
            sustained_v = (
                F.avg_pool1d(v_flag[None, None, :], kernel_size=lag + 1, stride=1, padding=lag // 2).view(-1)[:T]
                > 0.90
            )
            steady_200 = (df0_200ms < 0.025) & sustained_v[lag:]
            steady_note[lag:] = steady_200.float()
            steady_note[:lag] = steady_note[lag : min(T, 2 * lag)].mean()

        # 2. Low Syllable Envelope Modulation (Speech opens/closes syllables at 3-6Hz => high CV > 0.40;
        #    sustained singing/music maintains smooth continuous envelope => low CV < 0.25!)
        k = min(T, self.win_frames)
        if k % 2 == 0:
            k = max(1, k - 1)
        pad = k // 2

        voiced_density = F.avg_pool1d(v_flag[None, None, :], kernel_size=k, stride=1, padding=pad).view(-1)[:T]
        note_hold_ratio = (
            F.avg_pool1d(steady_note[None, None, :], kernel_size=k, stride=1, padding=pad).view(-1)[:T]
            / voiced_density.clamp(min=0.20)
        ).clamp(0.0, 1.0)

        env_mean = F.avg_pool1d(lin_env[None, None, :], kernel_size=k, stride=1, padding=pad).view(-1)[:T]
        env_sq_mean = F.avg_pool1d(lin_env.pow(2)[None, None, :], kernel_size=k, stride=1, padding=pad).view(-1)[:T]
        env_std = torch.sqrt((env_sq_mean - env_mean.pow(2)).clamp(min=1e-8))
        env_cv = env_std / (env_mean + 1e-5)  # Low (<0.28) in sustained songs, High (>0.45) in syllable speech!

        raw_score = (
            3.5 * (voiced_density - 0.80)
            + 4.5 * (note_hold_ratio - 0.55)
            + 2.8 * (0.32 - env_cv)
        )
        frame_probs = torch.sigmoid(raw_score) * (voiced_density > 0.50).float()

        # Extract contiguous song intervals >= min_song_duration_sec
        intervals: List[Tuple[float, float]] = []
        in_song = False
        s0 = 0
        for idx, p in enumerate(frame_probs.tolist()):
            if p >= self.prob_threshold and not in_song:
                in_song = True
                s0 = idx
            elif p < self.prob_threshold and in_song:
                in_song = False
                if idx - s0 >= self.min_song_frames:
                    intervals.append((round(s0 * self.hop_sec, 3), round(idx * self.hop_sec, 3)))
        if in_song and T - s0 >= self.min_song_frames:
            intervals.append((round(s0 * self.hop_sec, 3), round(T * self.hop_sec, 3)))

        active_probs = frame_probs[v_flag > 0.5]
        mean_p = float(active_probs.mean().item()) if active_probs.numel() > 0 else 0.0
        song_cov = sum(e - s for s, e in intervals) / max(1e-4, T * self.hop_sec)
        is_song = (song_cov >= 0.50) or (mean_p >= self.prob_threshold and T >= self.min_song_frames)

        return SongDetectionReport(
            is_predominantly_song=is_song,
            mean_song_probability=round(mean_p, 4),
            song_intervals_sec=intervals,
            frame_song_probs=frame_probs.cpu(),
        )
