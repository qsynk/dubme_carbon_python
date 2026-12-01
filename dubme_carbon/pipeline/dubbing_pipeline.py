"""
Production Anime Video & 3-Hour Long-Form Audio Omni-Dubbing Pipeline
=====================================================================
End-to-end orchestration powered by the unified 8-expert `CarbonDubbingSystem`:
  1. Constant-RAM O(1) Streaming Support up to 3+ Hours (10,800+ seconds of `.wav/.mp3/.flac/.mp4`)!
  2. Automatic Neural BGM, SFX & Noise Removal (`StudioNeuralStemDenoiser` disk-to-disk streaming)
  3. Automatic OP / ED / Insert-Song Detection & Bypass (`AnimeSongDetector` — 100% untouched songs!)
  4. Multi-Speaker VAD + Intra-Turn Speaker-Change Diarization
  5. Autonomous Per-Turn Execution:
       - Automatic Voice Recognition & Persistent Memory (`CharacterVoiceVault`)
       - Automatic Japanese Speech Transcription (`BilingualConformerASR`)
       - Autonomous Hindi/Hinglish Dubbing Script Creation (`HinglishScriptAdapterLM`)
       - 24kHz Speaker-Cloned NSF-Fourier Vocoding (`CarbonVocos`) + Mandatory `CarbonSign` Watermark
       - 2D Cel-Preserving Anime Mouth-Flap Retargeting (in `dub_video`, chapter-streamed for 3h films!)
  6. Studio Sidechain-Ducked BGM/SFX Remixing + `.srt` Dubbing Script Export + Forensic Verification!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image
import soundfile as sf
import torch
import torch.nn.functional as F

from dubme_carbon.dsp.song_detector import AnimeSongDetector
from dubme_carbon.models.carbon_system import CarbonDubbingSystem, DubbedSegmentOutput
from dubme_carbon.models.watermark import WatermarkDetectionResult


@dataclass
class CueSegment:
    start_sec: float
    end_sec: float
    ja_transcript: Optional[str] = None
    override_hinglish_script: Optional[str] = None
    character_id: Optional[str] = None


@dataclass
class TimedDubCueSummary:
    index: int
    start_sec: float
    end_sec: float
    character_id: str
    voice_recognized: bool
    speaker_f0_hz: float
    emotion: str
    ja_transcript: str
    hinglish_script: str
    watermark_snr_db: float


@dataclass
class LongAudioDubbingReport:
    output_master_wav_path: Path
    watermarked_vocals_wav_path: Path
    isolated_bgm_wav_path: Path
    srt_script_path: Path
    duration_sec: float
    cues: List[TimedDubCueSummary]
    skipped_song_intervals_sec: List[Tuple[float, float]]
    master_watermark_check: WatermarkDetectionResult
    sliced_cut_watermark_check: WatermarkDetectionResult


@dataclass
class VideoDubbingReport:
    output_video_path: Path
    watermarked_vocals_wav_path: Path
    mixed_master_wav_path: Path
    segments: List[DubbedSegmentOutput]
    master_watermark_check: WatermarkDetectionResult
    sliced_cut_watermark_check: WatermarkDetectionResult
    skipped_song_intervals_sec: List[Tuple[float, float]] = field(default_factory=list)
    srt_script_path: Optional[Path] = None


def _format_srt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000.0))
    if ms >= 1000:
        s += 1
        ms -= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt_cues(path: Path, cues: List[TimedDubCueSummary]) -> None:
    lines: List[str] = []
    for idx, c in enumerate(cues, start=1):
        lines.append(str(idx))
        lines.append(f"{_format_srt_ts(c.start_sec)} --> {_format_srt_ts(c.end_sec)}")
        lines.append(f"[{c.character_id}] {c.hinglish_script}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _split_island_on_speaker_changes(
    ja_slice: torch.Tensor,
    island_start_sec: float,
    sr: int,
    dsp,
    max_cue_sec: float = 10.5,
) -> List[CueSegment]:
    """Split a continuous speech island at mid-dialogue speaker handoffs (F0 + vocal-tract formant shift)."""
    dur = ja_slice.numel() / float(sr)
    if dur <= 2.6:
        return [CueSegment(round(island_start_sec, 3), round(island_start_sec + dur, 3))]

    mel = dsp.wav_to_mel(ja_slice.unsqueeze(0))[0]  # [80, T]
    lf0, voiced, log_en = dsp.extract_f0_and_energy(ja_slice.unsqueeze(0))
    lf0_1d = lf0[0]
    v_1d = voiced[0]
    en_1d = log_en[0]
    T = mel.shape[-1]

    win = 75  # 0.75s comparison windows left vs right
    cuts_frames: List[int] = [0]
    last_cut = 0

    for t in range(win, T - win, 15):
        if (t - last_cut) * 0.01 < 1.6:
            continue
        left_v = v_1d[t - win : t] > 0.5
        right_v = v_1d[t : t + win] > 0.5
        if left_v.sum() < 15 or right_v.sum() < 15:
            continue

        m_l = F.normalize(mel[:, t - win : t][:, left_v].mean(dim=-1), p=2, dim=0)
        m_r = F.normalize(mel[:, t : t + win][:, right_v].mean(dim=-1), p=2, dim=0)
        cos_dist = 1.0 - float(torch.dot(m_l, m_r).item())

        f0_l = float(lf0_1d[t - win : t][left_v].median().item())
        f0_r = float(lf0_1d[t : t + win][right_v].median().item())
        f0_diff = abs(f0_l - f0_r)

        # Split on clear speaker change OR if approaching max_cue_sec at a local energy dip
        local_dip = float(en_1d[max(0, t - 6) : min(T, t + 6)].min().item()) < float(en_1d.mean().item())
        if (cos_dist + 0.45 * f0_diff > 0.24 and local_dip) or ((t - last_cut) * 0.01 >= max_cue_sec):
            cuts_frames.append(t)
            last_cut = t

    cuts_frames.append(T)
    out: List[CueSegment] = []
    for k in range(len(cuts_frames) - 1):
        s_t = island_start_sec + cuts_frames[k] * 0.01
        e_t = island_start_sec + min(dur, cuts_frames[k + 1] * 0.01)
        if e_t - s_t >= 0.65:
            out.append(CueSegment(round(s_t, 3), round(e_t, 3)))
    return out


def _auto_segment_dialogue_excluding_songs(
    ja_vocal_track: torch.Tensor,
    sr: int,
    song_intervals: List[Tuple[float, float]],
    dsp=None,
    offset_sec: float = 0.0,
    max_cue_sec: float = 10.5,
) -> List[CueSegment]:
    """Automatically slice non-song dialogue islands AND split back-to-back multi-speaker turns."""
    hop = 240  # 10ms
    n_f = ja_vocal_track.numel() // hop
    if n_f < 20:
        dur = ja_vocal_track.numel() / float(sr)
        return [CueSegment(round(offset_sec, 3), round(offset_sec + dur, 3))] if dur >= 0.5 else []

    rms = torch.sqrt(ja_vocal_track[: n_f * hop].view(n_f, hop).pow(2).mean(dim=-1)).numpy()
    song_mask = np.zeros(n_f, dtype=bool)
    for s_t, e_t in song_intervals:
        rel_s = s_t - offset_sec
        rel_e = e_t - offset_sec
        if rel_e > 0.0 and rel_s < n_f * 0.01:
            song_mask[max(0, int(rel_s * 100)) : min(n_f, int(rel_e * 100))] = True

    active = (rms > 0.012) & (~song_mask)
    gap_s = None
    for i, v in enumerate(active):
        if not v and gap_s is None:
            gap_s = i
        elif v and gap_s is not None:
            if i - gap_s <= 28 and not song_mask[gap_s:i].any():
                active[gap_s:i] = True
            gap_s = None

    raw_islands: List[Tuple[float, float]] = []
    in_c = False
    c0 = 0
    total_dur = ja_vocal_track.numel() / float(sr)
    for i, v in enumerate(active):
        if v and not in_c:
            in_c = True
            c0 = i
        elif not v and in_c:
            in_c = False
            t0 = max(0.0, (c0 - 5) * 0.01)
            t1 = min(total_dur, (i + 5) * 0.01)
            if t1 - t0 >= 0.75:
                raw_islands.append((t0, t1))
    if in_c:
        t0 = max(0.0, (c0 - 5) * 0.01)
        if total_dur - t0 >= 0.75:
            raw_islands.append((t0, total_dur))

    cues: List[CueSegment] = []
    for t0, t1 in raw_islands:
        s0 = int(round(t0 * sr))
        s1 = int(round(t1 * sr))
        if dsp is not None and (t1 - t0) > 2.8:
            cues.extend(
                _split_island_on_speaker_changes(
                    ja_vocal_track[s0:s1], offset_sec + t0, sr, dsp, max_cue_sec=max_cue_sec
                )
            )
        else:
            # Cap at max_cue_sec if dsp not passed
            cur = t0
            while cur < t1:
                nxt = min(t1, cur + max_cue_sec)
                if nxt - cur >= 0.65:
                    cues.append(CueSegment(round(offset_sec + cur, 3), round(offset_sec + nxt, 3)))
                cur = nxt
    return cues


class AnimeVideoDubbingPipeline:
    """
    Studio Omni-Dubbing Pipeline supporting both short clips and 3+ Hour Feature Films / Audio Tracks!
    """

    def __init__(self, system: CarbonDubbingSystem, video_fps: int = 24) -> None:
        self.system = system
        self.video_fps = video_fps
        self.sr = system.cfg.dsp.sample_rate
        self.song_detector = AnimeSongDetector(dsp=system.dsp)

    def dub_long_audio(
        self,
        input_media_path: str | Path,
        output_master_wav_path: str | Path,
        clean_bgm_sfx_wav: Optional[str | Path] = None,
        style: str = "natural_hinglish",
        signature_id: int = 0x7A3,
        skip_songs: bool = True,
        window_sec: float = 60.0,
    ) -> LongAudioDubbingReport:
        """
        Stream-dub ANY long audio or movie track up to 3+ hours (10,800+ seconds) in O(1) constant memory:
          - Automatically strips background music, SFX, and noise via `StudioNeuralStemDenoiser`
          - Automatically detects & skips OP/ED/insert songs (`AnimeSongDetector`)
          - Automatically recognizes recurring character voices across all 3 hours (`CharacterVoiceVault`)
          - Automatically transcribes Japanese speech (`BilingualConformerASR`)
          - Autonomously generates natural Hindi/Hinglish dubbing scripts (`HinglishScriptAdapterLM`)
          - Synthesizes 24kHz speaker-cloned vocals + mandatory `CarbonSign` signature + sidechain BGM mix!
        """
        in_path = Path(input_media_path)
        out_master = Path(output_master_wav_path)
        out_master.parent.mkdir(parents=True, exist_ok=True)
        out_vocals = out_master.with_name(out_master.stem + "_vocals_watermarked.wav")
        out_bgm = out_master.with_name(out_master.stem + "_isolated_bgm.wav")
        out_srt = out_master.with_suffix(".srt")

        work_dir = Path(tempfile.mkdtemp(prefix="carbon_long_audio_"))
        try:
            src_24k_wav = work_dir / "source_24k.wav"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(in_path),
                    "-ac", "1", "-ar", str(self.sr),
                    "-c:a", "pcm_s16le",
                    str(src_24k_wav),
                ],
                check=True,
            )

            clean_ja_wav = work_dir / "clean_ja_vocals.wav"
            if clean_bgm_sfx_wav is not None and Path(clean_bgm_sfx_wav).exists():
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-i", str(clean_bgm_sfx_wav),
                        "-ac", "1", "-ar", str(self.sr),
                        "-c:a", "pcm_s16le",
                        str(out_bgm),
                    ],
                    check=True,
                )
                # Subtract clean BGM stream block-by-block and run gentle denoiser cleanup
                with (
                    sf.SoundFile(str(src_24k_wav), "r") as r_mix,
                    sf.SoundFile(str(out_bgm), "r") as r_bgm,
                    sf.SoundFile(str(clean_ja_wav), "w", samplerate=self.sr, channels=1, subtype="PCM_16") as w_ja,
                ):
                    total_samples = len(r_mix)
                    blk = self.sr * 30
                    pos = 0
                    while pos < total_samples:
                        m_chunk = r_mix.read(blk, dtype="float32")
                        b_chunk = r_bgm.read(m_chunk.size, dtype="float32")
                        if b_chunk.size < m_chunk.size:
                            b_chunk = np.pad(b_chunk, (0, m_chunk.size - b_chunk.size))
                        w_ja.write(np.clip(m_chunk - b_chunk, -1.0, 1.0))
                        pos += m_chunk.size
            else:
                total_samples = self.system.vocal_denoiser.separate_file_streaming(
                    input_wav_path=src_24k_wav,
                    out_vocals_path=clean_ja_wav,
                    out_bgm_path=out_bgm,
                )

            win_samples = max(self.sr * 10, int(round(window_sec * self.sr)))
            skipped_songs: List[Tuple[float, float]] = []
            cue_summaries: List[TimedDubCueSummary] = []
            scene_ctx = ""
            sample_verify_buf: Optional[torch.Tensor] = None

            with (
                sf.SoundFile(str(src_24k_wav), "r") as r_orig,
                sf.SoundFile(str(clean_ja_wav), "r") as r_ja,
                sf.SoundFile(str(out_bgm), "r") as r_bgm,
                sf.SoundFile(str(out_vocals), "w", samplerate=self.sr, channels=1, subtype="PCM_16") as w_voc,
                sf.SoundFile(str(out_master), "w", samplerate=self.sr, channels=1, subtype="PCM_16") as w_mst,
            ):
                pos = 0
                while pos < total_samples:
                    r_orig.seek(pos)
                    r_ja.seek(pos)
                    r_bgm.seek(pos)

                    orig_chunk = torch.from_numpy(r_orig.read(win_samples, dtype="float32"))
                    ja_chunk = torch.from_numpy(r_ja.read(orig_chunk.numel(), dtype="float32"))
                    bgm_chunk = torch.from_numpy(r_bgm.read(orig_chunk.numel(), dtype="float32"))
                    cur_n = orig_chunk.numel()
                    if cur_n == 0:
                        break
                    if bgm_chunk.numel() < cur_n:
                        bgm_chunk = F.pad(bgm_chunk, (0, cur_n - bgm_chunk.numel()))

                    win_offset_sec = pos / float(self.sr)
                    local_songs: List[Tuple[float, float]] = []
                    if skip_songs:
                        s_rep = self.song_detector.analyze(ja_chunk)
                        for ls, le in s_rep.song_intervals_sec:
                            abs_iv = (round(win_offset_sec + ls, 3), round(win_offset_sec + le, 3))
                            local_songs.append(abs_iv)
                            skipped_songs.append(abs_iv)

                    cues = _auto_segment_dialogue_excluding_songs(
                        ja_chunk,
                        sr=self.sr,
                        song_intervals=local_songs,
                        dsp=self.system.dsp,
                        offset_sec=win_offset_sec,
                    )

                    voc_buf = torch.zeros(cur_n, dtype=torch.float32)
                    dub_mask = torch.zeros(cur_n, dtype=torch.bool)

                    for cue in cues:
                        ls0 = max(0, int(round((cue.start_sec - win_offset_sec) * self.sr)))
                        ls1 = min(cur_n, int(round((cue.end_sec - win_offset_sec) * self.sr)))
                        if ls1 - ls0 < int(0.45 * self.sr):
                            continue
                        if skip_songs and self.song_detector.analyze(ja_chunk[ls0:ls1]).is_predominantly_song:
                            abs_iv = (round(cue.start_sec, 3), round(cue.end_sec, 3))
                            if abs_iv not in skipped_songs:
                                skipped_songs.append(abs_iv)
                                local_songs.append(abs_iv)
                            continue

                        dub_out = self.system.dub_segment(
                            ja_vocals_24k=ja_chunk[ls0:ls1],
                            style=style,
                            scene_context=scene_ctx,
                            signature_id=signature_id,
                            retarget_video_lips=False,
                        )
                        scene_ctx = dub_out.hinglish_script
                        fit = min(ls1 - ls0, dub_out.dubbed_vocals_24k.numel())
                        voc_buf[ls0 : ls0 + fit] = dub_out.dubbed_vocals_24k[:fit]
                        dub_mask[ls0 : ls0 + fit] = True

                        cue_summaries.append(
                            TimedDubCueSummary(
                                index=len(cue_summaries) + 1,
                                start_sec=cue.start_sec,
                                end_sec=cue.end_sec,
                                character_id=dub_out.character_id,
                                voice_recognized=dub_out.voice_recognized,
                                speaker_f0_hz=dub_out.speaker_f0_hz,
                                emotion=dub_out.detected_emotion,
                                ja_transcript=dub_out.ja_transcript,
                                hinglish_script=dub_out.hinglish_script,
                                watermark_snr_db=dub_out.watermark_snr_db,
                            )
                        )

                    vocal_env = F.avg_pool1d(
                        voc_buf.abs()[None, None, :], kernel_size=1200, stride=1, padding=600
                    ).view(-1)[:cur_n]
                    duck_gain = 1.0 - 0.32 * (vocal_env > 0.03).float()
                    mst_buf = (voc_buf + bgm_chunk * duck_gain).clamp(-0.98, 0.98)

                    # Restore 100% untouched original mix on skipped song intervals!
                    for abs_s, abs_e in local_songs:
                        i0 = max(0, int(round((abs_s - win_offset_sec) * self.sr)))
                        i1 = min(cur_n, int(round((abs_e - win_offset_sec) * self.sr)))
                        undub = ~dub_mask[i0:i1]
                        mst_buf[i0:i1] = torch.where(undub, orig_chunk[i0:i1], mst_buf[i0:i1])

                    if sample_verify_buf is None and int(dub_mask.sum().item()) >= int(1.1 * self.sr):
                        active_idx = torch.nonzero(dub_mask, as_tuple=False).view(-1)
                        i_s = int(active_idx[0].item())
                        i_e = min(cur_n, i_s + int(min(8.0, cur_n / self.sr) * self.sr))
                        sample_verify_buf = mst_buf[i_s:i_e].clone()

                    w_voc.write(voc_buf.numpy())
                    w_mst.write(mst_buf.numpy())
                    pos += cur_n

            write_srt_cues(out_srt, cue_summaries)

            if sample_verify_buf is not None and sample_verify_buf.numel() >= int(0.95 * self.sr):
                master_check = self.system.verify_vocal_signature(sample_verify_buf)
                cut_off = min(137, max(0, sample_verify_buf.numel() - int(0.95 * self.sr)))
                cut_slice = sample_verify_buf[cut_off : cut_off + int(0.95 * self.sr)]
                sliced_check = self.system.verify_vocal_signature(cut_slice)
            else:
                # Entire file was song/silence
                dummy = torch.zeros(self.sr)
                master_check = self.system.verify_vocal_signature(dummy)
                sliced_check = master_check

            return LongAudioDubbingReport(
                output_master_wav_path=out_master,
                watermarked_vocals_wav_path=out_vocals,
                isolated_bgm_wav_path=out_bgm,
                srt_script_path=out_srt,
                duration_sec=round(total_samples / float(self.sr), 3),
                cues=cue_summaries,
                skipped_song_intervals_sec=skipped_songs,
                master_watermark_check=master_check,
                sliced_cut_watermark_check=sliced_check,
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _render_video_chapter(
        self,
        in_video: Path,
        out_chapter_mp4: Path,
        chapter_start_sec: float,
        chapter_dur_sec: float,
        chapter_cues: List[CueSegment],
        ja_chunk: torch.Tensor,
        bgm_chunk: torch.Tensor,
        orig_chunk: torch.Tensor,
        local_songs: List[Tuple[float, float]],
        style: str,
        signature_id: int,
        skip_songs: bool,
        mouth_roi_box_norm: Tuple[float, float, float, float],
        scene_ctx_in: str,
        work_dir: Path,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[DubbedSegmentOutput], str]:
        """Render a single temporal video chapter (e.g. <= 60s) with bounded disk & RAM usage."""
        f_in = work_dir / "ch_in"
        f_out = work_dir / "ch_out"
        shutil.rmtree(f_in, ignore_errors=True)
        shutil.rmtree(f_out, ignore_errors=True)
        f_in.mkdir(parents=True, exist_ok=True)
        f_out.mkdir(parents=True, exist_ok=True)

        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{chapter_start_sec:.3f}",
                "-t", f"{chapter_dur_sec:.3f}",
                "-i", str(in_video),
                "-vf", f"fps={self.video_fps}",
                str(f_in / "frame_%05d.png"),
            ],
            check=True,
        )
        frame_files = sorted(f_in.glob("frame_*.png"))
        frames_rgb: List[np.ndarray] = [
            np.asarray(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0
            for fp in frame_files
        ]
        if not frames_rgb:
            raise RuntimeError(f"No video frames extracted for chapter starting at {chapter_start_sec}s")

        H_full, W_full, _ = frames_rgb[0].shape
        x0 = int(W_full * mouth_roi_box_norm[0])
        y0 = int(H_full * mouth_roi_box_norm[1])
        x1 = int(W_full * mouth_roi_box_norm[2])
        y1 = int(H_full * mouth_roi_box_norm[3])
        roi_sz = self.system.cfg.anime_vision.roi_size

        cur_n = orig_chunk.numel()
        voc_buf = torch.zeros(cur_n, dtype=torch.float32)
        dub_mask = torch.zeros(cur_n, dtype=torch.bool)
        seg_outputs: List[DubbedSegmentOutput] = []
        scene_ctx = scene_ctx_in

        for cue in chapter_cues:
            rel_s = max(0.0, cue.start_sec - chapter_start_sec)
            rel_e = min(chapter_dur_sec, cue.end_sec - chapter_start_sec)
            s_samp = max(0, int(round(rel_s * self.sr)))
            e_samp = min(cur_n, int(round(rel_e * self.sr)))
            if e_samp - s_samp < int(0.4 * self.sr):
                continue

            cue_dur = max(1e-3, (e_samp - s_samp) / float(self.sr))
            song_overlap = sum(
                max(0.0, min(chapter_start_sec + rel_e, se) - max(chapter_start_sec + rel_s, ss))
                for ss, se in local_songs
            )
            if skip_songs and (
                song_overlap >= 0.45 * cue_dur
                or (
                    cue.override_hinglish_script is None
                    and self.song_detector.analyze(ja_chunk[s_samp:e_samp]).is_predominantly_song
                )
            ):
                abs_iv = (round(chapter_start_sec + rel_s, 3), round(chapter_start_sec + rel_e, 3))
                if abs_iv not in local_songs:
                    local_songs.append(abs_iv)
                continue

            f_start = max(0, int(round(rel_s * self.video_fps)))
            f_end = min(len(frames_rgb), max(f_start + 1, int(round(rel_e * self.video_fps))))

            crops = []
            for f_idx in range(f_start, f_end):
                crop_np = frames_rgb[f_idx][y0:y1, x0:x1, :]
                crop_t = torch.from_numpy(crop_np).permute(2, 0, 1).unsqueeze(0)
                crop_resized = F.interpolate(
                    crop_t, size=(roi_sz, roi_sz), mode="bilinear", align_corners=False
                )[0]
                crops.append(crop_resized)
            roi_seq = torch.stack(crops, dim=0)

            dub_out = self.system.dub_segment(
                ja_vocals_24k=ja_chunk[s_samp:e_samp],
                ja_transcript=cue.ja_transcript,
                override_hinglish_script=cue.override_hinglish_script,
                anime_roi_frames=roi_seq,
                character_id_hint=cue.character_id,
                style=style,
                scene_context=scene_ctx,
                signature_id=signature_id,
                retarget_video_lips=True,
            )
            seg_outputs.append(dub_out)
            scene_ctx = dub_out.hinglish_script

            seg_wav = dub_out.dubbed_vocals_24k
            fit_len = min(e_samp - s_samp, seg_wav.numel())
            voc_buf[s_samp : s_samp + fit_len] = seg_wav[:fit_len]
            dub_mask[s_samp : s_samp + fit_len] = True

            if dub_out.retargeted_roi_frames is not None:
                ret_rois = dub_out.retargeted_roi_frames
                feather_y = np.linspace(0.0, 1.0, y1 - y0, dtype=np.float32)
                feather_y = np.minimum(feather_y * 6.0, (1.0 - feather_y) * 6.0).clip(0.0, 1.0)
                feather_x = np.linspace(0.0, 1.0, x1 - x0, dtype=np.float32)
                feather_x = np.minimum(feather_x * 6.0, (1.0 - feather_x) * 6.0).clip(0.0, 1.0)
                soft_box = (feather_y[:, None] * feather_x[None, :])[:, :, None]

                for local_i, f_idx in enumerate(range(f_start, f_end)):
                    if local_i >= ret_rois.shape[0]:
                        break
                    up_patch = F.interpolate(
                        ret_rois[local_i : local_i + 1],
                        size=(y1 - y0, x1 - x0),
                        mode="bilinear",
                        align_corners=False,
                    )[0].permute(1, 2, 0).numpy()
                    orig_patch = frames_rgb[f_idx][y0:y1, x0:x1, :]
                    frames_rgb[f_idx][y0:y1, x0:x1, :] = (1.0 - soft_box) * orig_patch + soft_box * up_patch

        vocal_env = F.avg_pool1d(
            voc_buf.abs()[None, None, :], kernel_size=1200, stride=1, padding=600
        ).view(-1)[:cur_n]
        duck_gain = 1.0 - 0.32 * (vocal_env > 0.03).float()
        mst_buf = (voc_buf + bgm_chunk * duck_gain).clamp(-0.98, 0.98)

        for ss, se in local_songs:
            i0 = max(0, int(round((ss - chapter_start_sec) * self.sr)))
            i1 = min(cur_n, int(round((se - chapter_start_sec) * self.sr)))
            un_dubbed_slice = ~dub_mask[i0:i1]
            mst_buf[i0:i1] = torch.where(un_dubbed_slice, orig_chunk[i0:i1], mst_buf[i0:i1])

        ch_wav = work_dir / "ch_master.wav"
        sf.write(str(ch_wav), mst_buf.numpy(), self.sr, subtype="PCM_16")
        for idx, arr in enumerate(frames_rgb, start=1):
            img_u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            Image.fromarray(img_u8).save(f_out / f"frame_{idx:05d}.png")

        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(self.video_fps),
                "-i", str(f_out / "frame_%05d.png"),
                "-i", str(ch_wav),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                str(out_chapter_mp4),
            ],
            check=True,
        )
        return voc_buf, mst_buf, dub_mask, seg_outputs, scene_ctx

    def dub_video(
        self,
        input_video_path: str | Path,
        output_video_path: str | Path,
        cues: Optional[List[CueSegment]] = None,
        clean_bgm_sfx_wav: Optional[str | Path] = None,
        style: str = "natural_hinglish",
        signature_id: int = 0x7A3,
        skip_songs: bool = True,
        explicit_song_intervals_sec: Optional[List[Tuple[float, float]]] = None,
        mouth_roi_box_norm: Tuple[float, float, float, float] = (0.25, 0.50, 0.75, 1.00),
        chapter_sec: float = 60.0,
    ) -> VideoDubbingReport:
        """
        Dub short anime clips OR 3+ hour anime feature films (.mp4) using bounded-memory chapter streaming!
        """
        in_video = Path(input_video_path)
        out_video = Path(output_video_path)
        out_video.parent.mkdir(parents=True, exist_ok=True)
        vocals_wav_out = out_video.with_name(out_video.stem + "_vocals_watermarked.wav")
        master_wav_out = out_video.with_name(out_video.stem + "_master_mix.wav")
        srt_out = out_video.with_suffix(".srt")

        work_dir = Path(tempfile.mkdtemp(prefix="carbon_dub_vid_"))
        try:
            extracted_wav_path = work_dir / "source_audio.wav"
            clean_ja_path = work_dir / "clean_ja.wav"
            clean_bgm_path = work_dir / "clean_bgm.wav"

            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(in_video),
                    "-ac", "1", "-ar", str(self.sr),
                    "-c:a", "pcm_s16le",
                    str(extracted_wav_path),
                ],
                check=True,
            )

            if clean_bgm_sfx_wav is not None and Path(clean_bgm_sfx_wav).exists():
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-i", str(clean_bgm_sfx_wav),
                        "-ac", "1", "-ar", str(self.sr),
                        "-c:a", "pcm_s16le",
                        str(clean_bgm_path),
                    ],
                    check=True,
                )
                with (
                    sf.SoundFile(str(extracted_wav_path), "r") as rm,
                    sf.SoundFile(str(clean_bgm_path), "r") as rb,
                    sf.SoundFile(str(clean_ja_path), "w", samplerate=self.sr, channels=1, subtype="PCM_16") as wj,
                ):
                    total_samples = len(rm)
                    blk = self.sr * 30
                    p = 0
                    while p < total_samples:
                        mc = rm.read(blk, dtype="float32")
                        bc = rb.read(mc.size, dtype="float32")
                        if bc.size < mc.size:
                            bc = np.pad(bc, (0, mc.size - bc.size))
                        wj.write(np.clip(mc - bc, -1.0, 1.0))
                        p += mc.size
            else:
                total_samples = self.system.vocal_denoiser.separate_file_streaming(
                    input_wav_path=extracted_wav_path,
                    out_vocals_path=clean_ja_path,
                    out_bgm_path=clean_bgm_path,
                )

            total_dur_sec = total_samples / float(self.sr)
            ch_samples = max(self.sr * 15, int(round(chapter_sec * self.sr)))

            all_segments: List[DubbedSegmentOutput] = []
            srt_cues: List[TimedDubCueSummary] = []
            all_skipped_songs: List[Tuple[float, float]] = list(explicit_song_intervals_sec or [])
            chapter_mp4s: List[Path] = []
            verify_sample_buf: Optional[torch.Tensor] = None
            fallback_master_buf: Optional[torch.Tensor] = None
            scene_ctx = ""

            with (
                sf.SoundFile(str(extracted_wav_path), "r") as r_orig,
                sf.SoundFile(str(clean_ja_path), "r") as r_ja,
                sf.SoundFile(str(clean_bgm_path), "r") as r_bgm,
                sf.SoundFile(str(vocals_wav_out), "w", samplerate=self.sr, channels=1, subtype="PCM_16") as w_voc,
                sf.SoundFile(str(master_wav_out), "w", samplerate=self.sr, channels=1, subtype="PCM_16") as w_mst,
            ):
                pos = 0
                ch_idx = 0
                while pos < total_samples:
                    r_orig.seek(pos)
                    r_ja.seek(pos)
                    r_bgm.seek(pos)

                    orig_chunk = torch.from_numpy(r_orig.read(ch_samples, dtype="float32"))
                    ja_chunk = torch.from_numpy(r_ja.read(orig_chunk.numel(), dtype="float32"))
                    bgm_chunk = torch.from_numpy(r_bgm.read(orig_chunk.numel(), dtype="float32"))
                    cur_n = orig_chunk.numel()
                    if cur_n == 0:
                        break
                    if bgm_chunk.numel() < cur_n:
                        bgm_chunk = F.pad(bgm_chunk, (0, cur_n - bgm_chunk.numel()))

                    ch_start = pos / float(self.sr)
                    ch_dur = cur_n / float(self.sr)
                    ch_end = ch_start + ch_dur

                    local_songs: List[Tuple[float, float]] = [
                        iv for iv in all_skipped_songs if iv[1] > ch_start and iv[0] < ch_end
                    ]
                    if skip_songs:
                        s_rep = self.song_detector.analyze(ja_chunk)
                        for ls, le in s_rep.song_intervals_sec:
                            abs_iv = (round(ch_start + ls, 3), round(ch_start + le, 3))
                            if abs_iv not in local_songs:
                                local_songs.append(abs_iv)
                            if abs_iv not in all_skipped_songs:
                                all_skipped_songs.append(abs_iv)

                    if cues is not None and len(cues) > 0:
                        ch_cues = [
                            CueSegment(
                                start_sec=max(ch_start, c.start_sec),
                                end_sec=min(ch_end, c.end_sec),
                                ja_transcript=c.ja_transcript,
                                override_hinglish_script=c.override_hinglish_script,
                                character_id=c.character_id,
                            )
                            for c in cues
                            if min(ch_end, c.end_sec) - max(ch_start, c.start_sec) >= 0.4
                        ]
                    else:
                        ch_cues = _auto_segment_dialogue_excluding_songs(
                            ja_chunk,
                            sr=self.sr,
                            song_intervals=local_songs if skip_songs else [],
                            dsp=self.system.dsp,
                            offset_sec=ch_start,
                        )

                    ch_mp4 = work_dir / f"chapter_{ch_idx:04d}.mp4"
                    voc_buf, mst_buf, dub_mask, ch_segs, scene_ctx = self._render_video_chapter(
                        in_video=in_video,
                        out_chapter_mp4=ch_mp4,
                        chapter_start_sec=ch_start,
                        chapter_dur_sec=ch_dur,
                        chapter_cues=ch_cues,
                        ja_chunk=ja_chunk,
                        bgm_chunk=bgm_chunk,
                        orig_chunk=orig_chunk,
                        local_songs=local_songs,
                        style=style,
                        signature_id=signature_id,
                        skip_songs=skip_songs,
                        mouth_roi_box_norm=mouth_roi_box_norm,
                        scene_ctx_in=scene_ctx,
                        work_dir=work_dir,
                    )
                    for iv in local_songs:
                        if iv not in all_skipped_songs:
                            all_skipped_songs.append(iv)

                    chapter_mp4s.append(ch_mp4)
                    all_segments.extend(ch_segs)
                    for seg, c_ref in zip(ch_segs, ch_cues[: len(ch_segs)]):
                        srt_cues.append(
                            TimedDubCueSummary(
                                index=len(srt_cues) + 1,
                                start_sec=c_ref.start_sec,
                                end_sec=c_ref.end_sec,
                                character_id=seg.character_id,
                                voice_recognized=seg.voice_recognized,
                                speaker_f0_hz=seg.speaker_f0_hz,
                                emotion=seg.detected_emotion,
                                ja_transcript=seg.ja_transcript,
                                hinglish_script=seg.hinglish_script,
                                watermark_snr_db=seg.watermark_snr_db,
                            )
                        )

                    w_voc.write(voc_buf.numpy())
                    w_mst.write(mst_buf.numpy())

                    if fallback_master_buf is None:
                        fallback_master_buf = mst_buf[: min(cur_n, self.sr * 6)].clone()
                    if verify_sample_buf is None and int(dub_mask.sum().item()) >= int(0.95 * self.sr):
                        act = torch.nonzero(dub_mask, as_tuple=False).view(-1)
                        i0 = int(act[0].item())
                        verify_sample_buf = mst_buf[i0 : min(cur_n, i0 + self.sr * 8)].clone()

                    pos += cur_n
                    ch_idx += 1

            if len(chapter_mp4s) == 1:
                shutil.copy2(chapter_mp4s[0], out_video)
            else:
                concat_list = work_dir / "concat.txt"
                concat_list.write_text(
                    "\n".join(f"file '{p.resolve()}'" for p in chapter_mp4s) + "\n",
                    encoding="utf-8",
                )
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-f", "concat", "-safe", "0",
                        "-i", str(concat_list),
                        "-c", "copy",
                        str(out_video),
                    ],
                    check=True,
                )

            write_srt_cues(srt_out, srt_cues)
            all_skipped_songs.sort()

            chk_buf = verify_sample_buf if verify_sample_buf is not None else (fallback_master_buf or torch.zeros(self.sr))
            master_check = self.system.verify_vocal_signature(chk_buf)
            cut_start = min(137, max(0, chk_buf.numel() - int(0.95 * self.sr)))
            cut_end = min(chk_buf.numel(), cut_start + int(0.95 * self.sr))
            sliced_check = self.system.verify_vocal_signature(chk_buf[cut_start:cut_end])

            return VideoDubbingReport(
                output_video_path=out_video,
                watermarked_vocals_wav_path=vocals_wav_out,
                mixed_master_wav_path=master_wav_out,
                segments=all_segments,
                master_watermark_check=master_check,
                sliced_cut_watermark_check=sliced_check,
                skipped_song_intervals_sec=all_skipped_songs,
                srt_script_path=srt_out,
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
