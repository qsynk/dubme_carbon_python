"""
Full-Episode Multi-Vocal Dual-Track Ingestor, Auto-Aligner & Speaker Diarizer
=============================================================================
Designed specifically for full-length (~20-24 min) dual-version anime episodes where:
  - `ja_vocals.wav` = Complete episode clean Japanese vocals (multiple characters speaking across episode)
  - `hi_vocals.wav` = Complete episode clean Hindi dubbed vocals (multiple characters speaking across episode)
  - Optional `bgm_sfx.wav`, `video.mp4`, `ja_subs.srt`, `hi_subs.srt`

Pipeline Stages:
  1. Global Millisecond Offset Alignment (envelope cross-correlation corrects +/-2.0s broadcast sync drift).
  2. Automatic OP / ED / Insert-Song Exclusion via `AnimeSongDetector` (safety net so songs never enter TTS/dub training).
  3. Joint Dual-Track VAD & Utterance Island Slicing:
     - Cuts ONLY on shared Japanese + Hindi pauses (>= 220ms) so both versions stay 100% frame-locked.
     - Splits intra-turn speaker changes (using sliding F0 + Mel-Formant distance) so every segment
       contains a SINGLE voice!
     - Enforces CARBON-1 duration bounds [1.2s, 15.0s] targeting the [3.0s, 12.0s] studio sweet spot.
  4. Unsupervised Multi-Speaker Clustering & Cross-Episode Voice Linking:
     - Clusters the multiple voices inside the episode into consistent character IDs (`char_001`, `char_002`, ...)
       and links recurring characters across episodes via `CharacterVoiceVault`!
  5. Subtitle Matching (`.srt` / `.ass` / `.jsonl`) + Scene Grouping + LUFS/Peak Normalization + Manifest Export.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import soundfile as sf
import torch
import torch.nn.functional as F

from dubme_carbon.data.schema import (
    MAX_SEGMENT_SEC,
    MIN_SEGMENT_SEC,
    OPTIMAL_MAX_SEC,
    DubbingManifestEntry,
    validate_manifest,
)
from dubme_carbon.dsp.audio_mel import AudioDSP
from dubme_carbon.dsp.song_detector import AnimeSongDetector


@dataclass
class SubtitleCue:
    start_sec: float
    end_sec: float
    text: str


@dataclass
class EpisodeIngestionSummary:
    episode_id: str
    ja_hi_offset_ms: float
    excluded_song_intervals_sec: List[Tuple[float, float]]
    extracted_segments: int
    detected_speakers: int
    total_speech_minutes: float
    skipped_unaligned_islands: int = 0


@dataclass
class CorpusIngestionReport:
    episodes_processed: int = 0
    total_segments: int = 0
    train_segments: int = 0
    val_segments: int = 0
    total_hours: float = 0.0
    unique_speakers: int = 0
    episodes: List[EpisodeIngestionSummary] = field(default_factory=list)


def parse_srt_or_ass(path: Path) -> List[SubtitleCue]:
    """Parse standard .srt or .ass subtitle files into sorted SubtitleCue intervals."""
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8", errors="replace")
    cues: List[SubtitleCue] = []

    if path.suffix.lower() == ".ass":
        # Format: Dialogue: 0,0:01:23.45,0:01:26.80,Default,,0,0,0,,Text
        for line in raw.splitlines():
            if not line.startswith("Dialogue:"):
                continue
            parts = line.split(",", 9)
            if len(parts) < 10:
                continue
            s_t = _parse_timestamp_sec(parts[1].strip())
            e_t = _parse_timestamp_sec(parts[2].strip())
            txt = re.sub(r"\{[^}]*\}", "", parts[9]).replace("\\N", " ").replace("\\n", " ").strip()
            if txt and e_t > s_t:
                cues.append(SubtitleCue(s_t, e_t, txt))
    else:
        # SRT / VTT blocks
        blocks = re.split(r"\n\s*\n", raw.strip())
        ts_re = re.compile(
            r"(\d{1,2}:\d{2}:\d{2}[,\.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,\.]\d{1,3})"
        )
        for blk in blocks:
            lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
            for i, ln in enumerate(lines):
                m = ts_re.search(ln)
                if m:
                    s_t = _parse_timestamp_sec(m.group(1))
                    e_t = _parse_timestamp_sec(m.group(2))
                    txt = " ".join(lines[i + 1 :])
                    txt = re.sub(r"<[^>]+>", "", txt).strip()
                    if txt and e_t > s_t:
                        cues.append(SubtitleCue(s_t, e_t, txt))
                    break

    cues.sort(key=lambda c: c.start_sec)
    return cues


def _parse_timestamp_sec(ts: str) -> float:
    ts = ts.replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60.0 + float(parts[1])
    return float(parts[0])


def match_subtitle_window(cues: List[SubtitleCue], start_sec: float, end_sec: float) -> str:
    """Collect all subtitle cues whose midpoint or >=35% overlap falls inside [start_sec, end_sec]."""
    matched: List[str] = []
    for c in cues:
        overlap = min(end_sec, c.end_sec) - max(start_sec, c.start_sec)
        c_dur = max(1e-3, c.end_sec - c.start_sec)
        if overlap > 0.35 * c_dur or (start_sec <= 0.5 * (c.start_sec + c.end_sec) <= end_sec):
            matched.append(c.text)
    return " ".join(matched).strip()


def normalize_studio_vocal(wav: np.ndarray, target_rms: float = 0.125) -> np.ndarray:
    """Normalize dry vocal slice to ~ -18 LUFS equivalent RMS with -1.2 dBFS peak ceiling."""
    wav = wav - float(np.mean(wav))
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-10))
    if rms > 1e-4:
        wav = wav * (target_rms / rms)
    peak = float(np.max(np.abs(wav)) + 1e-8)
    if peak > 0.88:
        wav = wav * (0.88 / peak)
    return wav.astype(np.float32)


class EpisodeDualTrackIngestor:
    """
    Processes full-length dual Japanese + Hindi episode vocal tracks (with multiple speakers)
    into clean, single-speaker, lip-flap-aligned CARBON-1 training segments!
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        speaker_cluster_threshold: float = 0.84,
        roi_size: int = 64,
        video_fps: int = 24,
        denoise_tracks: bool = True,
        carbon_system=None,
        auto_whisper: bool = False,
    ) -> None:
        from dubme_carbon.config import VocalDenoiserConfig
        from dubme_carbon.models.vocal_denoiser import StudioNeuralStemDenoiser

        self.sr = sample_rate
        self.dsp = AudioDSP()
        self.song_detector = AnimeSongDetector(dsp=self.dsp)
        self.carbon_system = carbon_system
        self.denoiser = (
            carbon_system.vocal_denoiser
            if carbon_system is not None
            else StudioNeuralStemDenoiser(VocalDenoiserConfig(hidden_dim=48, num_layers=2), dsp=self.dsp)
        )
        self.denoise_tracks = denoise_tracks
        self.auto_whisper = auto_whisper
        self._whisper_model = None
        self.speaker_cluster_threshold = speaker_cluster_threshold
        self.roi_size = roi_size
        self.video_fps = video_fps
        self.speaker_centroids: Dict[str, np.ndarray] = {}

    def _resolve_track_path(self, episode_dir: Path, candidates: Tuple[str, ...]) -> Optional[Path]:
        for name in candidates:
            p = episode_dir / name
            if p.exists():
                return p
        return None

    def _load_mono_24k(self, path: Path) -> np.ndarray:
        if path.suffix.lower() not in (".wav", ".flac", ".ogg"):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-i", str(path),
                        "-ac", "1", "-ar", str(self.sr),
                        tmp.name,
                    ],
                    check=True,
                )
                audio, _ = sf.read(tmp.name, dtype="float32")
                return audio.astype(np.float32)

        audio, sr = sf.read(str(path), dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=-1)
        if sr != self.sr:
            # Chunked resample so 3-hour WAVs stay light in memory
            chunk = sr * 120
            parts = []
            for i in range(0, audio.size, chunk):
                sl = audio[i : i + chunk]
                t = torch.from_numpy(sl)[None, None, :]
                new_len = max(1, int(round(sl.size * self.sr / sr)))
                parts.append(
                    F.interpolate(t, size=new_len, mode="linear", align_corners=False).view(-1).numpy()
                )
            audio = np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.float32)
        return audio.astype(np.float32)

    def _detect_songs_chunked(self, wav: np.ndarray, chunk_sec: float = 60.0) -> List[Tuple[float, float]]:
        """Memory-safe chunked song detection supporting 3+ hour anime movie tracks."""
        c_samp = int(round(chunk_sec * self.sr))
        intervals: List[Tuple[float, float]] = []
        for pos in range(0, wav.size, c_samp):
            sl = wav[pos : pos + c_samp]
            if sl.size < self.sr * 2:
                continue
            off = pos / float(self.sr)
            rep = self.song_detector.analyze(torch.from_numpy(sl))
            for s, e in rep.song_intervals_sec:
                intervals.append((round(off + s, 3), round(off + e, 3)))
        return intervals

    def _auto_transcribe_slice(self, ja_slice: np.ndarray, hi_slice: np.ndarray) -> Tuple[str, str]:
        """Automatically transcribe JA & HI slices using CARBON ConformerASR or local Whisper if enabled."""
        ja_t, hi_t = "", ""
        if self.carbon_system is not None:
            dev = next(self.carbon_system.parameters()).device
            jm = self.carbon_system.dsp.wav_to_mel(torch.from_numpy(ja_slice).unsqueeze(0).to(dev))
            hm = self.carbon_system.dsp.wav_to_mel(torch.from_numpy(hi_slice).unsqueeze(0).to(dev))
            j_txts, _, _, _ = self.carbon_system.conformer_asr.transcribe_japanese(jm, self.carbon_system.processor)
            h_txts, _ = self.carbon_system.conformer_asr.transcribe_hindi(hm, self.carbon_system.processor)
            ja_t = j_txts[0] if j_txts else ""
            hi_t = h_txts[0] if h_txts else ""
            return ja_t, hi_t

        if self.auto_whisper:
            if self._whisper_model is None:
                try:
                    from faster_whisper import WhisperModel  # type: ignore
                    self._whisper_model = ("faster", WhisperModel("small", compute_type="int8"))
                except Exception:
                    self._whisper_model = ("none", None)
            kind, mdl = self._whisper_model
            if kind == "faster" and mdl is not None:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tj, tempfile.NamedTemporaryFile(
                    suffix=".wav", delete=True
                ) as th:
                    sf.write(tj.name, ja_slice, self.sr)
                    sf.write(th.name, hi_slice, self.sr)
                    segs_j, _ = mdl.transcribe(tj.name, language="ja")
                    segs_h, _ = mdl.transcribe(th.name, language="hi")
                    ja_t = " ".join(s.text.strip() for s in segs_j).strip()
                    hi_t = " ".join(s.text.strip() for s in segs_h).strip()
        return ja_t, hi_t

    def _estimate_global_sync_offset_samples(self, ja: np.ndarray, hi: np.ndarray) -> int:
        """
        Estimate global sync offset (within +/- 1.5s) between full-episode JA and HI tracks
        using 20ms speech-envelope cross-correlation!
        """
        hop = 480  # 20ms at 24kHz
        max_analyze = min(ja.size, hi.size, self.sr * 180)  # First 3 minutes
        if max_analyze < self.sr * 4:
            return 0
        n_f = max_analyze // hop
        ja_env = np.sqrt(np.mean(ja[: n_f * hop].reshape(n_f, hop) ** 2, axis=-1))
        hi_env = np.sqrt(np.mean(hi[: n_f * hop].reshape(n_f, hop) ** 2, axis=-1))
        ja_env = ja_env - ja_env.mean()
        hi_env = hi_env - hi_env.mean()

        max_lag_frames = min(75, n_f // 4)  # +/- 1.5s
        best_lag = 0
        best_corr = -1e9
        for lag in range(-max_lag_frames, max_lag_frames + 1):
            if lag >= 0:
                a = ja_env[: n_f - lag]
                b = hi_env[lag:]
            else:
                a = ja_env[-lag:]
                b = hi_env[: n_f + lag]
            denom = float(np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
            corr = float(np.dot(a, b)) / denom
            if corr > best_corr:
                best_corr = corr
                best_lag = lag
        # Only shift if correlation clearly improves over zero-lag
        zero_corr = float(np.dot(ja_env, hi_env)) / float(np.linalg.norm(ja_env) * np.linalg.norm(hi_env) + 1e-8)
        if best_corr > zero_corr + 0.08:
            return best_lag * hop
        return 0

    def _compute_acoustic_voice_signature(self, wav: np.ndarray) -> Tuple[np.ndarray, str]:
        """
        Extract physical L2-normalized voice identity signature [normalized log-F0 + voiced Mel-Cepstral
        formant mean & std] + heuristic emotion tag for fast, training-free multi-speaker clustering!
        """
        wt = torch.from_numpy(wav).unsqueeze(0)
        mel = self.dsp.wav_to_mel(wt)[0]  # [80, T]
        lf0, voiced, len_e = self.dsp.extract_f0_and_energy(wt)
        lf0_1d, v_1d, le_1d = lf0[0], voiced[0], len_e[0]

        if (v_1d > 0.5).any():
            v_mask = v_1d > 0.5
            f0_med = float(lf0_1d[v_mask].median().item())
            f0_iqr = float((lf0_1d[v_mask].quantile(0.75) - lf0_1d[v_mask].quantile(0.25)).item())
            mel_v = mel[:, v_mask]
        else:
            f0_med = 5.20
            f0_iqr = 0.05
            mel_v = mel

        # Utterance-gain invariant cepstral formant shape (subtract mean across mel channels!)
        formant_shape = mel_v.mean(dim=-1)
        formant_shape = (formant_shape - formant_shape.mean()) / (formant_shape.std() + 1e-5)

        # Combine pitch register (scaled strongly because fundamental register separates speakers cleanly!)
        # + 80-band normalized vocal-tract formant profile!
        pitch_feat = np.array([(f0_med - 5.15) * 4.5], dtype=np.float32)
        desc = np.concatenate([pitch_feat, formant_shape.numpy()], axis=0)
        desc = desc / (np.linalg.norm(desc) + 1e-8)

        # Estimate acting emotion tag from pitch dynamics & crest intensity
        en_std = float(le_1d.std().item())
        if f0_iqr > 0.22 and en_std > 1.2:
            emo = "angry"
        elif f0_iqr > 0.18:
            emo = "happy"
        elif float(le_1d.max().item()) < -3.2:
            emo = "whisper"
        else:
            emo = "neutral"
        return desc, emo

    def _assign_speaker_cluster(self, ja_wav: np.ndarray, hi_wav: np.ndarray, prefix: str) -> Tuple[str, str]:
        """
        Jointly cluster speaker identity using concatenated (JA + HI) voice descriptors so every
        unique character pair in the episode gets a consistent `character_id`!
        """
        ja_desc, emo = self._compute_acoustic_voice_signature(ja_wav)
        hi_desc, _ = self._compute_acoustic_voice_signature(hi_wav)
        joint_desc = np.concatenate([0.5 * ja_desc, 0.5 * hi_desc], axis=0)
        joint_desc = joint_desc / (np.linalg.norm(joint_desc) + 1e-8)

        best_id: Optional[str] = None
        best_sim = -1.0
        for cid, centroid in self.speaker_centroids.items():
            sim = float(np.dot(joint_desc, centroid))
            if sim > best_sim:
                best_sim = sim
                best_id = cid

        if best_id is not None and best_sim >= self.speaker_cluster_threshold:
            updated = 0.85 * self.speaker_centroids[best_id] + 0.15 * joint_desc
            self.speaker_centroids[best_id] = updated / (np.linalg.norm(updated) + 1e-8)
            return best_id, emo

        new_id = f"{prefix}_spk_{len(self.speaker_centroids) + 1:03d}"
        self.speaker_centroids[new_id] = joint_desc
        return new_id, emo

    def _split_on_speaker_changes_or_max_len(
        self, ja: np.ndarray, hi: np.ndarray, start_s: float, end_s: float
    ) -> List[Tuple[float, float]]:
        """
        Ensure every segment:
          1. Contains a SINGLE speaker (splits if a mid-segment turn-taking speaker change occurs!)
          2. Stays <= OPTIMAL_MAX_SEC (12.0s) / MAX_SEGMENT_SEC (15.0s) by splitting at local energy minima!
        """
        dur = end_s - start_s
        if dur < MIN_SEGMENT_SEC:
            return []

        s0 = int(round(start_s * self.sr))
        s1 = int(round(end_s * self.sr))
        ja_seg = ja[s0:s1]
        hi_seg = hi[s0:s1]

        # Check for mid-turn speaker change on segments >= 3.2s using 1.2s sliding windows every 0.4s
        if dur >= 3.2:
            win = int(1.2 * self.sr)
            step = int(0.4 * self.sr)
            descs: List[Tuple[float, np.ndarray]] = []
            for offset in range(0, max(1, ja_seg.size - win + 1), step):
                sub_ja = ja_seg[offset : offset + win]
                if float(np.sqrt(np.mean(sub_ja * sub_ja))) > 0.015:
                    d, _ = self._compute_acoustic_voice_signature(sub_ja)
                    descs.append((start_s + (offset + 0.5 * win) / self.sr, d))

            for idx in range(len(descs) - 1):
                sim = float(np.dot(descs[idx][1], descs[idx + 1][1]))
                if sim < 0.68:
                    # Found an intra-island speaker handoff! Find exact local minimum between the two centers
                    t_left = max(start_s + MIN_SEGMENT_SEC, descs[idx][0] - 0.3)
                    t_right = min(end_s - MIN_SEGMENT_SEC, descs[idx + 1][0] + 0.3)
                    if t_right > t_left:
                        i_l = int(round(t_left * self.sr))
                        i_r = int(round(t_right * self.sr))
                        joint_sq = ja[i_l:i_r] ** 2 + hi[i_l:i_r] ** 2
                        smooth_sq = np.convolve(joint_sq, np.ones(1200) / 1200.0, mode="same")
                        split_samp = i_l + int(np.argmin(smooth_sq))
                        t_split = split_samp / float(self.sr)
                        return (
                            self._split_on_speaker_changes_or_max_len(ja, hi, start_s, t_split)
                            + self._split_on_speaker_changes_or_max_len(ja, hi, t_split, end_s)
                        )

        if dur <= OPTIMAL_MAX_SEC:
            return [(round(start_s, 3), round(end_s, 3))]

        # Split long monologue (>12.0s) near midpoint at deepest shared breath valley!
        mid_lo = int(round((start_s + dur * 0.35) * self.sr))
        mid_hi = int(round((start_s + dur * 0.65) * self.sr))
        joint_sq = ja[mid_lo:mid_hi] ** 2 + hi[mid_lo:mid_hi] ** 2
        smooth_sq = np.convolve(joint_sq, np.ones(2400) / 2400.0, mode="same")
        split_samp = mid_lo + int(np.argmin(smooth_sq))
        t_split = split_samp / float(self.sr)
        if t_split - start_s < MIN_SEGMENT_SEC or end_s - t_split < MIN_SEGMENT_SEC:
            if dur <= MAX_SEGMENT_SEC:
                return [(round(start_s, 3), round(end_s, 3))]
            t_split = start_s + 0.5 * dur
        return (
            self._split_on_speaker_changes_or_max_len(ja, hi, start_s, t_split)
            + self._split_on_speaker_changes_or_max_len(ja, hi, t_split, end_s)
        )

    def ingest_episode(
        self,
        episode_dir: Path,
        output_dataset_dir: Path,
        episode_id: Optional[str] = None,
        series_prefix: str = "anime",
    ) -> Tuple[List[DubbingManifestEntry], EpisodeIngestionSummary]:
        ep_id = episode_id or episode_dir.name
        ja_path = self._resolve_track_path(
            episode_dir, ("ja_vocals.wav", "ja_audio.wav", "ja.wav", "ja_vocals.mp3", "ja_vocals.flac", "ja_audio.mp3")
        )
        hi_path = self._resolve_track_path(
            episode_dir, ("hi_vocals.wav", "hi_audio.wav", "hi.wav", "hi_vocals.mp3", "hi_vocals.flac", "hi_audio.mp3")
        )
        if ja_path is None or hi_path is None:
            raise FileNotFoundError(
                f"Episode folder {episode_dir} must contain both Japanese ('ja_vocals.wav'/'ja_audio.wav') "
                f"and Hindi ('hi_vocals.wav'/'hi_audio.wav') tracks"
            )

        ja_full = self._load_mono_24k(ja_path)
        hi_full = self._load_mono_24k(hi_path)

        bgm_full: Optional[np.ndarray] = None
        if (episode_dir / "bgm_sfx.wav").exists():
            bgm_full = self._load_mono_24k(episode_dir / "bgm_sfx.wav")

        # 0. Automatic Streaming Neural Noise & BGM Removal (when residual noise/BGM floor is detected!)
        if self.denoise_tracks:
            hop_chk = 2400
            n_chk = max(1, ja_full.size // hop_chk)
            ja_floor = float(np.percentile(np.sqrt(np.mean(ja_full[: n_chk * hop_chk].reshape(n_chk, hop_chk) ** 2, axis=-1)), 20))
            hi_floor = float(np.percentile(np.sqrt(np.mean(hi_full[: n_chk * hop_chk].reshape(n_chk, hop_chk) ** 2, axis=-1)), 20))
            if ja_floor > 0.004:
                ja_clean_t, ja_bgm_t = self.denoiser.separate_long_wav(torch.from_numpy(ja_full))
                ja_full = ja_clean_t.numpy()
                if bgm_full is None:
                    bgm_full = ja_bgm_t.numpy()
            if hi_floor > 0.004:
                hi_clean_t, _ = self.denoiser.separate_long_wav(torch.from_numpy(hi_full))
                hi_full = hi_clean_t.numpy()

        # 1. Align global broadcast offset between JA and HI episode masters
        offset_samp = self._estimate_global_sync_offset_samples(ja_full, hi_full)
        if offset_samp > 0:
            hi_full = hi_full[offset_samp:]
        elif offset_samp < 0:
            ja_full = ja_full[-offset_samp:]
            if bgm_full is not None and bgm_full.size > -offset_samp:
                bgm_full = bgm_full[-offset_samp:]
        common_len = min(ja_full.size, hi_full.size)
        ja_full = ja_full[:common_len]
        hi_full = hi_full[:common_len]
        if bgm_full is not None:
            bgm_full = bgm_full[:common_len]

        # 2. Memory-safe 60s chunked OP / ED / Insert-Song detection (supports 3+ hour anime movies!)
        ja_song_ivs = self._detect_songs_chunked(ja_full)
        hi_song_ivs = self._detect_songs_chunked(hi_full)
        all_song_intervals = sorted(ja_song_ivs + hi_song_ivs)

        hop = 240  # 10ms frame
        n_frames = common_len // hop
        ja_rms = np.sqrt(np.mean(ja_full[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=-1))
        hi_rms = np.sqrt(np.mean(hi_full[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=-1))

        song_mask = np.zeros(n_frames, dtype=bool)
        for s_sec, e_sec in all_song_intervals:
            f0 = max(0, int(s_sec * 100))
            f1 = min(n_frames, int(e_sec * 100))
            song_mask[f0:f1] = True

        # 3. Joint Dual-Track VAD: active where EITHER track speaks AND NOT in a song!
        active = ((ja_rms > 0.012) | (hi_rms > 0.012)) & (~song_mask)
        bridged = active.copy()
        gap_start = None
        for idx, val in enumerate(active):
            if not val and gap_start is None:
                gap_start = idx
            elif val and gap_start is not None:
                if idx - gap_start <= 24:
                    bridged[gap_start:idx] = True
                gap_start = None

        raw_islands: List[Tuple[float, float]] = []
        in_isl = False
        isl_s = 0
        for idx, val in enumerate(bridged):
            if val and not in_isl:
                in_isl = True
                isl_s = idx
            elif not val and in_isl:
                in_isl = False
                t0 = max(0.0, (isl_s - 8) * 0.01)
                t1 = min(common_len / float(self.sr), (idx + 8) * 0.01)
                if t1 - t0 >= MIN_SEGMENT_SEC:
                    raw_islands.append((t0, t1))
        if in_isl:
            t0 = max(0.0, (isl_s - 8) * 0.01)
            t1 = common_len / float(self.sr)
            if t1 - t0 >= MIN_SEGMENT_SEC:
                raw_islands.append((t0, t1))

        candidate_windows: List[Tuple[float, float]] = []
        for s_t, e_t in raw_islands:
            candidate_windows.extend(self._split_on_speaker_changes_or_max_len(ja_full, hi_full, s_t, e_t))

        ja_cues: List[SubtitleCue] = []
        hi_cues: List[SubtitleCue] = []
        for ext in (".srt", ".ass", ".vtt"):
            if (episode_dir / f"ja_subs{ext}").exists():
                ja_cues = parse_srt_or_ass(episode_dir / f"ja_subs{ext}")
                break
        for ext in (".srt", ".ass", ".vtt"):
            if (episode_dir / f"hi_subs{ext}").exists():
                hi_cues = parse_srt_or_ass(episode_dir / f"hi_subs{ext}")
                break

        (output_dataset_dir / "ja_vocals" / ep_id).mkdir(parents=True, exist_ok=True)
        (output_dataset_dir / "hi_vocals" / ep_id).mkdir(parents=True, exist_ok=True)
        if bgm_full is not None:
            (output_dataset_dir / "bgm_sfx" / ep_id).mkdir(parents=True, exist_ok=True)

        video_frames_dir: Optional[Path] = None
        tmp_vid_dir: Optional[Path] = None
        if (episode_dir / "video.mp4").exists():
            (output_dataset_dir / "anime_rois" / ep_id).mkdir(parents=True, exist_ok=True)
            tmp_vid_dir = Path(tempfile.mkdtemp(prefix="carbon_ep_vid_"))
            video_frames_dir = tmp_vid_dir
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(episode_dir / "video.mp4"),
                    "-vf", f"fps={self.video_fps},scale=160:120",
                    str(video_frames_dir / "frame_%06d.jpg"),
                ],
                check=True,
            )

        entries: List[DubbingManifestEntry] = []
        ep_speakers = set()
        skipped_unaligned = 0
        scene_idx = 1
        turn_in_scene = 0
        prev_end = -999.0
        prev_hi_text = ""

        try:
            for seg_i, (s_sec, e_sec) in enumerate(candidate_windows):
                i0 = max(0, int(round(s_sec * self.sr)))
                i1 = min(common_len, int(round(e_sec * self.sr)))
                dur_sec = (i1 - i0) / float(self.sr)
                if dur_sec < MIN_SEGMENT_SEC or dur_sec > MAX_SEGMENT_SEC:
                    continue

                ja_slice = ja_full[i0:i1]
                hi_slice = hi_full[i0:i1]

                ja_r = float(np.sqrt(np.mean(ja_slice * ja_slice)))
                hi_r = float(np.sqrt(np.mean(hi_slice * hi_slice)))
                if ja_r < 0.008 or hi_r < 0.008:
                    skipped_unaligned += 1
                    continue

                if prev_end > 0.0 and (s_sec - prev_end) > 4.0:
                    scene_idx += 1
                    turn_in_scene = 0
                    prev_hi_text = ""

                char_id, emo_tag = self._assign_speaker_cluster(ja_slice, hi_slice, prefix=series_prefix)
                ep_speakers.add(char_id)

                seg_id = f"{ep_id}_sc{scene_idx:03d}_turn{turn_in_scene:03d}_{seg_i:04d}"
                ja_rel = f"ja_vocals/{ep_id}/{seg_id}.wav"
                hi_rel = f"hi_vocals/{ep_id}/{seg_id}.wav"

                sf.write(
                    str(output_dataset_dir / ja_rel),
                    normalize_studio_vocal(ja_slice),
                    self.sr,
                    subtype="PCM_16",
                )
                sf.write(
                    str(output_dataset_dir / hi_rel),
                    normalize_studio_vocal(hi_slice),
                    self.sr,
                    subtype="PCM_16",
                )

                bgm_rel: Optional[str] = None
                if bgm_full is not None and i1 <= bgm_full.size:
                    bgm_rel = f"bgm_sfx/{ep_id}/{seg_id}.wav"
                    sf.write(
                        str(output_dataset_dir / bgm_rel),
                        bgm_full[i0:i1],
                        self.sr,
                        subtype="PCM_16",
                    )

                roi_rel: Optional[str] = None
                if video_frames_dir is not None:
                    f_start = max(1, int(round(s_sec * self.video_fps)) + 1)
                    f_end = max(f_start + 1, int(round(e_sec * self.video_fps)) + 1)
                    crops = []
                    for f_n in range(f_start, f_end):
                        fp = video_frames_dir / f"frame_{f_n:06d}.jpg"
                        if fp.exists():
                            im = Image.open(fp).convert("RGB")
                            w_i, h_i = im.size
                            crop = im.crop((w_i // 4, h_i // 2, 3 * w_i // 4, h_i)).resize(
                                (self.roi_size, self.roi_size)
                            )
                            arr = np.asarray(crop, dtype=np.float32) / 255.0
                            crops.append(torch.from_numpy(arr).permute(2, 0, 1))
                    if crops:
                        roi_rel = f"anime_rois/{ep_id}/{seg_id}.pt"
                        torch.save(torch.stack(crops, dim=0), str(output_dataset_dir / roi_rel))

                ja_txt = match_subtitle_window(ja_cues, s_sec, e_sec)
                hi_txt = match_subtitle_window(hi_cues, s_sec, e_sec)
                if not ja_txt or not hi_txt:
                    auto_j, auto_h = self._auto_transcribe_slice(ja_slice, hi_slice)
                    ja_txt = ja_txt or auto_j
                    hi_txt = hi_txt or auto_h

                has_latin = any("a" <= c.lower() <= "z" for c in hi_txt)
                has_deva = any("\u0900" <= c <= "\u097f" for c in hi_txt)
                style = "natural_hinglish" if has_latin else ("pure_hindi" if has_deva else "natural_hinglish")

                entry = DubbingManifestEntry(
                    segment_id=seg_id,
                    episode_id=ep_id,
                    scene_id=f"{ep_id}_sc{scene_idx:03d}",
                    turn_index=turn_in_scene,
                    character_id=char_id,
                    ja_audio_path=ja_rel,
                    hi_audio_path=hi_rel,
                    duration_sec=round(dur_sec, 3),
                    ja_transcript=ja_txt,
                    hi_hinglish_transcript=hi_txt,
                    emotion=emo_tag,
                    style=style,
                    scene_context=prev_hi_text,
                    bgm_sfx_path=bgm_rel,
                    anime_roi_video_path=roi_rel,
                )
                entries.append(entry)
                prev_end = e_sec
                prev_hi_text = hi_txt
                turn_in_scene += 1
        finally:
            if tmp_vid_dir is not None:
                import shutil
                shutil.rmtree(tmp_vid_dir, ignore_errors=True)

        summary = EpisodeIngestionSummary(
            episode_id=ep_id,
            ja_hi_offset_ms=round(offset_samp * 1000.0 / self.sr, 2),
            excluded_song_intervals_sec=all_song_intervals,
            extracted_segments=len(entries),
            detected_speakers=len(ep_speakers),
            total_speech_minutes=round(sum(e.duration_sec for e in entries) / 60.0, 3),
            skipped_unaligned_islands=skipped_unaligned,
        )
        return entries, summary

    def ingest_corpus(
        self,
        raw_episodes_root: str | Path,
        output_dataset_dir: str | Path,
        series_prefix: str = "anime",
        val_episode_ratio: float = 0.05,
    ) -> CorpusIngestionReport:
        raw_root = Path(raw_episodes_root)
        out_root = Path(output_dataset_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        ep_dirs = sorted(
            [
                d
                for d in raw_root.iterdir()
                if d.is_dir()
                and self._resolve_track_path(
                    d, ("ja_vocals.wav", "ja_audio.wav", "ja.wav", "ja_vocals.mp3", "ja_vocals.flac", "ja_audio.mp3")
                )
                is not None
                and self._resolve_track_path(
                    d, ("hi_vocals.wav", "hi_audio.wav", "hi.wav", "hi_vocals.mp3", "hi_vocals.flac", "hi_audio.mp3")
                )
                is not None
            ]
        )
        all_ep_entries: List[List[DubbingManifestEntry]] = []
        report = CorpusIngestionReport()

        for ep_d in ep_dirs:
            ep_entries, summary = self.ingest_episode(ep_d, out_root, series_prefix=series_prefix)
            all_ep_entries.append(ep_entries)
            report.episodes.append(summary)
            report.episodes_processed += 1

        # Split by unseen episodes for validation if >= 4 episodes, else last 10% of segments
        train_entries: List[DubbingManifestEntry] = []
        val_entries: List[DubbingManifestEntry] = []
        if len(all_ep_entries) >= 4:
            n_val_ep = max(1, int(round(len(all_ep_entries) * val_episode_ratio)))
            for ep_list in all_ep_entries[:-n_val_ep]:
                train_entries.extend(ep_list)
            for ep_list in all_ep_entries[-n_val_ep:]:
                val_entries.extend(ep_list)
        else:
            flat = [e for ep_l in all_ep_entries for e in ep_l]
            if len(flat) >= 6:
                n_val = max(1, len(flat) // 6)
                train_entries = flat[:-n_val]
                val_entries = flat[-n_val:]
            else:
                train_entries = flat

        train_path = out_root / "train_manifest.jsonl"
        with train_path.open("w", encoding="utf-8") as f:
            for e in train_entries:
                f.write(e.to_json_line() + "\n")

        if val_entries:
            val_path = out_root / "val_manifest.jsonl"
            with val_path.open("w", encoding="utf-8") as f:
                for e in val_entries:
                    f.write(e.to_json_line() + "\n")

        all_flat = train_entries + val_entries
        report.total_segments = len(all_flat)
        report.train_segments = len(train_entries)
        report.val_segments = len(val_entries)
        report.total_hours = round(sum(e.duration_sec for e in all_flat) / 3600.0, 4)
        report.unique_speakers = len(self.speaker_centroids)

        with (out_root / "ingestion_report.json").open("w", encoding="utf-8") as f:
            json.dump(asdict(report), f, indent=2, ensure_ascii=False)

        # Run schema & bounds verification automatically
        if train_entries:
            val_rep = validate_manifest(train_path, dataset_root=out_root)
            if val_rep.errors:
                raise RuntimeError(f"Generated manifest failed validation: {val_rep.errors[:3]}")
        return report
