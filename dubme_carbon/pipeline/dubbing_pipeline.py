"""
Production Anime Video Dubbing Pipeline
=======================================
End-to-end orchestration from Japanese Anime Video (.mp4) -> Studio Hindi/Hinglish Dubbed Video (.mp4):
  1. FFmpeg audio/frame demuxing (24kHz audio + 24fps RGB frames)
  2. Vocal / BGM+SFX spectral median-harmonic separation (or studio stem ingestion)
  3. Multi-turn dubbing with:
       - Persistent CharacterVoiceVault (consistent voice reuse across scenes & episodes)
       - Isochrony-aware Hinglish code-switched script generation
       - Flap-locked OT-CFM + CarbonVocos 24kHz synthesis
       - Mandatory CarbonSign imperceptible vocal watermarking on every vocal stem
       - 2D Cel-Preserving Anime Mouth-Flap visual retargeting composited onto full video frames
  4. Studio BGM/SFX sidechain ducking + AAC/H.264 MP4 muxing + Forensic Watermark Verification!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image
import scipy.ndimage
import soundfile as sf
import torch
import torch.nn.functional as F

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
class VideoDubbingReport:
    output_video_path: Path
    watermarked_vocals_wav_path: Path
    mixed_master_wav_path: Path
    segments: List[DubbedSegmentOutput]
    master_watermark_check: WatermarkDetectionResult
    sliced_cut_watermark_check: WatermarkDetectionResult


def spectral_vocal_bgm_separate(
    mix_wav_24k: torch.Tensor, dsp
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Lightweight Median-Filtering Harmonic-Percussive / Vocal-Accompaniment Separator
    for single-track anime mixes when clean studio stems are not provided:
      - Steady BGM chords span long horizontal time windows; transient SFX span tall vertical bins;
      - Dynamic vocal formants occupy the 180 Hz - 4800 Hz speech band!
    """
    orig_len = mix_wav_24k.numel()
    spec = dsp.stft(mix_wav_24k.unsqueeze(0))[0]  # [F, T]
    mag = spec.abs().cpu().numpy()
    phase = spec / (spec.abs() + 1e-8)

    # Horizontal median filter captures sustained background music chords
    bgm_est = scipy.ndimage.median_filter(mag, size=(1, 19))
    vocal_residual = np.clip(mag - 0.85 * bgm_est, a_min=0.0, a_max=None)

    # Soft Wiener mask focused on vocal frequencies (bins 6..210 -> ~150 Hz..5250 Hz)
    freq_weight = np.zeros((mag.shape[0], 1), dtype=np.float32)
    freq_weight[6:215, 0] = 1.0
    vocal_mask = (vocal_residual * freq_weight) / (mag + 1e-6)
    vocal_mask = np.clip(vocal_mask, 0.0, 1.0)

    v_mask_t = torch.from_numpy(vocal_mask).to(spec.device)
    vocal_spec = (v_mask_t * spec).unsqueeze(0)
    bgm_spec = ((1.0 - 0.75 * v_mask_t) * spec).unsqueeze(0)

    vocals = dsp.istft(vocal_spec, length=orig_len)[0]
    bgm_sfx = dsp.istft(bgm_spec, length=orig_len)[0]
    return vocals, bgm_sfx


class AnimeVideoDubbingPipeline:
    """Full studio video dubbing workflow powered by CARBON-1."""

    def __init__(self, system: CarbonDubbingSystem, video_fps: int = 24) -> None:
        self.system = system
        self.video_fps = video_fps
        self.sr = system.cfg.dsp.sample_rate

    def dub_video(
        self,
        input_video_path: str | Path,
        output_video_path: str | Path,
        cues: Optional[List[CueSegment]] = None,
        clean_bgm_sfx_wav: Optional[str | Path] = None,
        style: str = "natural_hinglish",
        signature_id: int = 0x7A3,
        mouth_roi_box_norm: Tuple[float, float, float, float] = (0.25, 0.50, 0.75, 1.00),
    ) -> VideoDubbingReport:
        in_video = Path(input_video_path)
        out_video = Path(output_video_path)
        out_video.parent.mkdir(parents=True, exist_ok=True)

        work_dir = Path(tempfile.mkdtemp(prefix="carbon_dub_"))
        try:
            # 1. Extract 24kHz mono audio & 24fps RGB frames via FFmpeg
            extracted_wav_path = work_dir / "source_audio.wav"
            frames_in_dir = work_dir / "frames_in"
            frames_out_dir = work_dir / "frames_out"
            frames_in_dir.mkdir(parents=True, exist_ok=True)
            frames_out_dir.mkdir(parents=True, exist_ok=True)

            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(in_video),
                    "-ac", "1", "-ar", str(self.sr),
                    str(extracted_wav_path),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(in_video),
                    "-vf", f"fps={self.video_fps}",
                    str(frames_in_dir / "frame_%05d.png"),
                ],
                check=True,
            )

            audio_np, _ = sf.read(str(extracted_wav_path), dtype="float32")
            full_mix = torch.from_numpy(audio_np).float()
            total_samples = full_mix.numel()
            total_sec = float(total_samples) / float(self.sr)

            if clean_bgm_sfx_wav is not None and Path(clean_bgm_sfx_wav).exists():
                bgm_np, _ = sf.read(str(clean_bgm_sfx_wav), dtype="float32")
                if bgm_np.ndim == 2:
                    bgm_np = bgm_np.mean(axis=-1)
                bgm_track = torch.from_numpy(bgm_np[:total_samples]).float()
                if bgm_track.numel() < total_samples:
                    bgm_track = F.pad(bgm_track, (0, total_samples - bgm_track.numel()))
                ja_vocal_track = (full_mix - bgm_track).clamp(-1.0, 1.0)
            else:
                ja_vocal_track, bgm_track = spectral_vocal_bgm_separate(full_mix, self.system.dsp)

            frame_files = sorted(frames_in_dir.glob("frame_*.png"))
            frames_rgb: List[np.ndarray] = [
                np.asarray(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0
                for fp in frame_files
            ]
            if not frames_rgb:
                raise RuntimeError(f"No video frames extracted from {in_video}")
            H_full, W_full, _ = frames_rgb[0].shape
            x0 = int(W_full * mouth_roi_box_norm[0])
            y0 = int(H_full * mouth_roi_box_norm[1])
            x1 = int(W_full * mouth_roi_box_norm[2])
            y1 = int(H_full * mouth_roi_box_norm[3])
            roi_sz = self.system.cfg.anime_vision.roi_size

            if cues is None or len(cues) == 0:
                cues = [CueSegment(start_sec=0.0, end_sec=total_sec)]

            dubbed_vocal_timeline = torch.zeros(total_samples, dtype=torch.float32)
            seg_outputs: List[DubbedSegmentOutput] = []
            scene_ctx = ""

            for cue in cues:
                s_samp = max(0, int(round(cue.start_sec * self.sr)))
                e_samp = min(total_samples, int(round(cue.end_sec * self.sr)))
                if e_samp - s_samp < int(0.4 * self.sr):
                    continue

                f_start = max(0, int(round(cue.start_sec * self.video_fps)))
                f_end = min(len(frames_rgb), max(f_start + 1, int(round(cue.end_sec * self.video_fps))))

                # Extract anime mouth ROI sequence [Tv, 3, roi_sz, roi_sz]
                crops = []
                for f_idx in range(f_start, f_end):
                    crop_np = frames_rgb[f_idx][y0:y1, x0:x1, :]
                    crop_t = torch.from_numpy(crop_np).permute(2, 0, 1).unsqueeze(0)
                    crop_resized = F.interpolate(crop_t, size=(roi_sz, roi_sz), mode="bilinear", align_corners=False)[0]
                    crops.append(crop_resized)
                roi_seq = torch.stack(crops, dim=0)

                dub_out = self.system.dub_segment(
                    ja_vocals_24k=ja_vocal_track[s_samp:e_samp],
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

                # Place watermarked dubbed vocals onto master vocal timeline
                seg_wav = dub_out.dubbed_vocals_24k
                fit_len = min(e_samp - s_samp, seg_wav.numel())
                dubbed_vocal_timeline[s_samp : s_samp + fit_len] = seg_wav[:fit_len]

                # Composite retargeted 2D anime mouth ROI smoothly back onto full video frames!
                if dub_out.retargeted_roi_frames is not None:
                    ret_rois = dub_out.retargeted_roi_frames  # [Tv, 3, roi_sz, roi_sz]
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
                        frames_rgb[f_idx][y0:y1, x0:x1, :] = (
                            (1.0 - soft_box) * orig_patch + soft_box * up_patch
                        )

            # 2. Studio Sidechain Ducking: gently duck BGM by -3.5 dB when Hindi vocals are active
            vocal_env = F.avg_pool1d(
                dubbed_vocal_timeline.abs()[None, None, :], kernel_size=1200, stride=1, padding=600
            ).view(-1)[:total_samples]
            duck_gain = 1.0 - 0.32 * (vocal_env > 0.03).float()
            master_mix = (dubbed_vocal_timeline + bgm_track * duck_gain).clamp(-0.98, 0.98)

            # Save vocal stem & mixed master WAVs alongside output video
            vocals_wav_out = out_video.with_name(out_video.stem + "_vocals_watermarked.wav")
            master_wav_out = out_video.with_name(out_video.stem + "_master_mix.wav")
            sf.write(str(vocals_wav_out), dubbed_vocal_timeline.numpy(), self.sr, subtype="PCM_16")
            sf.write(str(master_wav_out), master_mix.numpy(), self.sr, subtype="PCM_16")

            # Save composited anime frames & mux H.264 + AAC MP4!
            for idx, arr in enumerate(frames_rgb, start=1):
                img_u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                Image.fromarray(img_u8).save(frames_out_dir / f"frame_{idx:05d}.png")

            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-framerate", str(self.video_fps),
                    "-i", str(frames_out_dir / "frame_%05d.png"),
                    "-i", str(master_wav_out),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k",
                    "-shortest",
                    str(out_video),
                ],
                check=True,
            )

            # 3. Forensic CarbonSign Watermark Verification:
            #    (a) Full master mix with BGM + SFX
            #    (b) Arbitrary 0.95-second cut snippet from the middle of the mixed master!
            master_check = self.system.verify_vocal_signature(master_mix)
            cut_start = min(max(0, total_samples // 5 + 137), max(0, total_samples - int(0.95 * self.sr)))
            cut_end = min(total_samples, cut_start + int(0.95 * self.sr))
            sliced_check = self.system.verify_vocal_signature(master_mix[cut_start:cut_end])

            return VideoDubbingReport(
                output_video_path=out_video,
                watermarked_vocals_wav_path=vocals_wav_out,
                mixed_master_wav_path=master_wav_out,
                segments=seg_outputs,
                master_watermark_check=master_check,
                sliced_cut_watermark_check=sliced_check,
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
