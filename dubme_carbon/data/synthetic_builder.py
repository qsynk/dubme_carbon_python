"""
Synthetic Multi-Character Anime Episode & Parallel Dubbing Dataset Builder
==========================================================================
Generates realistic test/smoke datasets matching the exact 500-hour studio folder layout:
  - Distinct character formant + harmonic voices (male protagonist, female lead, rival boss)
  - Expressive emotional contours (angry battle shout, shock gasp, happy genki, calm whisper)
  - Authentic Japanese anime lines paired with natural Hindi + English code-switched scripts
  - 2D cel-shaded anime mouth ROI tensors + actual 24fps MP4 anime video clip via Pillow + FFmpeg!
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image, ImageDraw
import soundfile as sf
import torch

from dubme_carbon.data.schema import DubbingManifestEntry
from dubme_carbon.text.hinglish_processor import HinglishProcessor


CHARACTER_SPECS: Dict[str, Dict[str, object]] = {
    "char_ren": {
        "name": "Ren (Hero)",
        "base_f0": 142.0,
        "formants": (520.0, 1480.0, 2550.0),
        "skin_rgb": (248, 224, 206),
        "hair_rgb": (36, 48, 92),
    },
    "char_aki": {
        "name": "Aki (Heroine)",
        "base_f0": 238.0,
        "formants": (680.0, 1850.0, 2920.0),
        "skin_rgb": (252, 232, 218),
        "hair_rgb": (186, 58, 82),
    },
    "char_kaido": {
        "name": "Kaido (Captain)",
        "base_f0": 104.0,
        "formants": (440.0, 1220.0, 2280.0),
        "skin_rgb": (232, 204, 182),
        "hair_rgb": (48, 48, 56),
    },
}

ANIME_DIALOGUE_BANK: List[Tuple[str, str, str, str]] = [
    ("char_ren", "angry", "待って！それは絶対に無理だ、隊長！", "Ruko! Yeh bilkul impossible hai, captain!"),
    ("char_aki", "shock", "嘘でしょ…パワーレベルが急上昇してる！", "Kya?! Power level bahut tezi se badh raha hai!"),
    ("char_kaido", "neutral", "落ち着け。作戦はもう準備できている。", "Relax karo. Hamara plan abhi bilkul ready hai."),
    ("char_ren", "happy", "よし、みんなで行こう！チャンスは今だ！", "Chalo team, abhi chalte hain! Yeh hamara final chance hai!"),
    ("char_aki", "panic", "危ない！シールドがもう限界よ、早く逃げて！", "Danger hai! Shield abhi limit pe hai, jaldi bhaago!"),
    ("char_kaido", "whisper", "静かにしろ…ターゲットはすぐ近くにいる。", "Dheere bolo... target bilkul yahan paas mein hai."),
]


def synthesize_formant_speech(
    phoneme_apertures: List[float],
    duration_sec: float,
    base_f0: float,
    formants: Tuple[float, float, float],
    emotion: str,
    sample_rate: int = 24000,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Synthesize clean studio-like harmonic formant vocal waveform [N] + 100Hz mouth aperture [T_mel]
    with realistic voiced/pause syllable envelopes so pitch, formants, and lip flaps correlate!
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * sample_rate))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)

    # Build syllable envelope from phoneme aperture sequence
    ap_arr = np.array(phoneme_apertures, dtype=np.float32)
    if ap_arr.size < 2:
        ap_arr = np.array([0.0, 0.8, 0.2, 0.9, 0.0], dtype=np.float32)
    sample_aperture = np.interp(
        np.linspace(0.0, 1.0, n_samples, dtype=np.float32),
        np.linspace(0.0, 1.0, ap_arr.size, dtype=np.float32),
        ap_arr,
    )

    # Emotion pitch & energy modulation
    emo_pitch_scale = {"angry": 1.28, "shock": 1.35, "happy": 1.18, "panic": 1.25, "whisper": 0.92}.get(emotion, 1.0)
    emo_vibrato = 0.06 if emotion in ("angry", "panic", "shock") else 0.025
    f0_curve = base_f0 * emo_pitch_scale * (
        1.0 + 0.12 * np.sin(2.0 * math.pi * 1.4 * t) + emo_vibrato * np.sin(2.0 * math.pi * 5.5 * t)
    )
    phase = 2.0 * math.pi * np.cumsum(f0_curve / float(sample_rate))

    # Rich glottal harmonic pulse train filtered by speaker-specific vocal-tract formants!
    sig = np.zeros(n_samples, dtype=np.float32)
    f1, f2, f3 = formants
    for k in range(1, 16):
        harm_freq = f0_curve * k
        valid = (harm_freq < sample_rate * 0.46).astype(np.float32)
        # Formant resonance weighting
        r1 = np.exp(-0.5 * ((harm_freq - f1 * (0.85 + 0.35 * sample_aperture)) / 190.0) ** 2)
        r2 = 0.65 * np.exp(-0.5 * ((harm_freq - f2) / 280.0) ** 2)
        r3 = 0.35 * np.exp(-0.5 * ((harm_freq - f3) / 360.0) ** 2)
        gain = (0.35 / k + r1 + r2 + r3) * valid
        sig += gain * np.sin(k * phase)

    # Add subtle consonant aspiration burst at transitions
    aspiration = rng.normal(0.0, 0.03, size=n_samples).astype(np.float32) * (
        (sample_aperture > 0.08) & (sample_aperture < 0.42)
    )
    voiced_env = np.clip(sample_aperture * 1.35, 0.0, 1.0)
    # Smooth envelope with 15ms moving average
    win = max(1, int(0.015 * sample_rate))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    smooth_env = np.convolve(voiced_env, kernel, mode="same")

    wav = (sig * smooth_env + aspiration).astype(np.float32)
    peak = float(np.max(np.abs(wav)) + 1e-6)
    wav = (wav / peak) * 0.65
    return wav, sample_aperture


def draw_anime_frame(
    size: int,
    flap_state: int,
    skin_rgb: Tuple[int, int, int],
    hair_rgb: Tuple[int, int, int],
    full_frame_hw: Tuple[int, int] | None = None,
) -> Image.Image:
    """Render a crisp 2D cel-shaded anime character face/mouth frame with sharp ink lines."""
    W, H = full_frame_hw if full_frame_hw is not None else (size, size)
    img = Image.new("RGB", (W, H), (28, 34, 54))
    draw = ImageDraw.Draw(img)

    cx, cy = W // 2, H // 2
    r_face = min(W, H) * 0.38
    # Anime cel face + chin contour
    draw.ellipse((cx - r_face, cy - r_face, cx + r_face, cy + r_face), fill=skin_rgb, outline=(22, 18, 24), width=2)
    # Spiky anime bangs
    draw.pieslice(
        (cx - r_face * 1.05, cy - r_face * 1.1, cx + r_face * 1.05, cy + r_face * 0.2),
        start=180,
        end=360,
        fill=hair_rgb,
        outline=(18, 16, 22),
    )
    # Expressive anime eyes
    eye_y = cy - r_face * 0.18
    eye_dx = r_face * 0.38
    ew, eh = max(3, int(r_face * 0.20)), max(3, int(r_face * 0.24))
    for ex in (cx - eye_dx, cx + eye_dx):
        draw.ellipse((ex - ew, eye_y - eh, ex + ew, eye_y + eh), fill=(250, 252, 255), outline=(18, 18, 22), width=2)
        draw.ellipse((ex - ew // 2, eye_y - eh // 2, ex + ew // 2, eye_y + eh // 2), fill=hair_rgb)

    # Discrete 5-state 2D anime mouth flap in lower face ROI!
    my = int(cy + r_face * 0.42)
    mw = max(4, int(r_face * 0.28))
    if flap_state == 0:  # CLOSED: crisp horizontal ink line
        draw.line((cx - mw, my, cx + mw, my), fill=(24, 18, 22), width=2)
    elif flap_state == 1:  # HALF_OPEN
        mh = max(2, int(r_face * 0.10))
        draw.rounded_rectangle((cx - mw, my - mh, cx + mw, my + mh), radius=2, fill=(175, 68, 78), outline=(24, 18, 22), width=2)
    elif flap_state == 2:  # OPEN
        mh = max(4, int(r_face * 0.20))
        draw.rounded_rectangle((cx - mw, my - mh, cx + mw, my + mh), radius=4, fill=(165, 52, 64), outline=(24, 18, 22), width=2)
        draw.ellipse((cx - mw + 2, my, cx + mw - 2, my + mh - 1), fill=(228, 112, 122))
    elif flap_state == 3:  # WIDE_SHOUT
        mh = max(6, int(r_face * 0.28))
        mw_w = int(mw * 1.25)
        draw.rounded_rectangle((cx - mw_w, my - mh, cx + mw_w, my + mh), radius=5, fill=(148, 40, 52), outline=(20, 14, 18), width=2)
        draw.rectangle((cx - mw_w + 3, my - mh + 2, cx + mw_w - 3, my - mh + 5), fill=(248, 248, 252))
    else:  # CLENCHED_SMILE
        mh = max(3, int(r_face * 0.14))
        draw.rounded_rectangle((cx - mw, my - mh, cx + mw, my + mh), radius=3, fill=(246, 246, 250), outline=(24, 18, 22), width=2)
    return img


def build_synthetic_dubbing_dataset(
    output_dir: str | Path,
    num_segments: int = 12,
    roi_size: int = 48,
    sample_rate: int = 24000,
    video_fps: int = 24,
    render_demo_mp4: bool = True,
) -> Path:
    """
    Create a complete multi-character Japanese->Hinglish parallel anime dataset + sample .mp4 video
    adhering strictly to CARBON-1's 500-hour manifest schema (segment durations in optimal 3.2s-4.5s window).
    """
    root = Path(output_dir)
    (root / "ja_vocals").mkdir(parents=True, exist_ok=True)
    (root / "hi_vocals").mkdir(parents=True, exist_ok=True)
    (root / "bgm_sfx").mkdir(parents=True, exist_ok=True)
    (root / "anime_rois").mkdir(parents=True, exist_ok=True)

    proc = HinglishProcessor()
    entries: List[DubbingManifestEntry] = []
    prev_line = ""

    for idx in range(num_segments):
        char_id, emo, ja_text, hi_text = ANIME_DIALOGUE_BANK[idx % len(ANIME_DIALOGUE_BANK)]
        spec = CHARACTER_SPECS[char_id]
        dur_sec = 3.2 + 0.3 * (idx % 4)  # Optimal sweet-spot segment lengths (3.2s - 4.1s)!

        pv = proc.text_to_phonemes_and_visemes(hi_text)
        hi_wav, sample_ap = synthesize_formant_speech(
            phoneme_apertures=pv.aperture_targets,
            duration_sec=dur_sec,
            base_f0=float(spec["base_f0"]),  # type: ignore[arg-type]
            formants=spec["formants"],       # type: ignore[arg-type]
            emotion=emo,
            sample_rate=sample_rate,
            seed=100 + idx,
        )
        # Japanese vocal uses exact same speaker voice tract (base_f0 & formants) + emotion!
        ja_wav, _ = synthesize_formant_speech(
            phoneme_apertures=pv.aperture_targets[::-1],
            duration_sec=dur_sec,
            base_f0=float(spec["base_f0"]),  # type: ignore[arg-type]
            formants=spec["formants"],       # type: ignore[arg-type]
            emotion=emo,
            sample_rate=sample_rate,
            seed=500 + idx,
        )

        # Separate stereo/mono anime BGM+SFX bed
        t = np.arange(hi_wav.size, dtype=np.float32) / float(sample_rate)
        bgm = (0.05 * np.sin(2.0 * math.pi * 196.0 * t) + 0.04 * np.sin(2.0 * math.pi * 293.66 * t)).astype(np.float32)

        seg_id = f"ep01_sc{(idx // 3) + 1:02d}_turn{idx:03d}"
        ja_rel = f"ja_vocals/{seg_id}.wav"
        hi_rel = f"hi_vocals/{seg_id}.wav"
        bgm_rel = f"bgm_sfx/{seg_id}.wav"
        roi_rel = f"anime_rois/{seg_id}.pt"

        sf.write(str(root / ja_rel), ja_wav, sample_rate, subtype="PCM_16")
        sf.write(str(root / hi_rel), hi_wav, sample_rate, subtype="PCM_16")
        sf.write(str(root / bgm_rel), bgm, sample_rate, subtype="PCM_16")

        # Render 24fps 2D anime mouth ROI sequence synchronized on 2s (12 drawings/sec held 2 frames each!)
        n_frames = int(round(dur_sec * video_fps))
        flap_states: List[int] = []
        roi_tensors: List[torch.Tensor] = []
        for f_i in range(n_frames):
            # Anime "on twos": hold mouth drawing every 2 frames!
            anchor_f = (f_i // 2) * 2
            s_idx = min(sample_ap.size - 1, int(anchor_f / float(n_frames) * sample_ap.size))
            ap_v = float(sample_ap[s_idx])
            if ap_v < 0.15:
                st = 0
            elif ap_v < 0.45:
                st = 1
            elif ap_v < 0.85:
                st = 2
            else:
                st = 3
            flap_states.append(st)

            full_img = draw_anime_frame(
                size=roi_size * 2,
                flap_state=st,
                skin_rgb=spec["skin_rgb"],  # type: ignore[arg-type]
                hair_rgb=spec["hair_rgb"],  # type: ignore[arg-type]
            )
            # Crop lower-face mouth ROI
            W_i, H_i = full_img.size
            mouth_crop = full_img.crop((W_i // 4, H_i // 2, 3 * W_i // 4, H_i)).resize((roi_size, roi_size))
            arr = np.asarray(mouth_crop, dtype=np.float32) / 255.0
            roi_tensors.append(torch.from_numpy(arr).permute(2, 0, 1))

        roi_stack = torch.stack(roi_tensors, dim=0)  # [Tv, 3, H, W]
        torch.save(roi_stack, str(root / roi_rel))

        entry = DubbingManifestEntry(
            segment_id=seg_id,
            episode_id="ep01",
            scene_id=f"sc{(idx // 3) + 1:02d}",
            turn_index=idx % 3,
            character_id=char_id,
            ja_audio_path=ja_rel,
            hi_audio_path=hi_rel,
            duration_sec=round(dur_sec, 3),
            ja_transcript=ja_text,
            hi_hinglish_transcript=hi_text,
            emotion=emo,
            style="natural_hinglish",
            scene_context=prev_line,
            bgm_sfx_path=bgm_rel,
            anime_roi_video_path=roi_rel,
            mouth_flap_states=flap_states,
        )
        entries.append(entry)
        prev_line = hi_text

    manifest_path = root / "train_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(e.to_json_line() + "\n")

    # Optionally render a complete playable 24fps Japanese Anime MP4 video clip for end-to-end video dubbing tests!
    if render_demo_mp4 and entries:
        frames_dir = root / "_demo_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        e0 = entries[0]
        spec0 = CHARACTER_SPECS[e0.character_id]
        for f_i, st in enumerate(e0.mouth_flap_states or []):
            frame_img = draw_anime_frame(
                size=256,
                flap_state=st,
                skin_rgb=spec0["skin_rgb"],  # type: ignore[arg-type]
                hair_rgb=spec0["hair_rgb"],  # type: ignore[arg-type]
                full_frame_hw=(320, 240),
            )
            frame_img.save(frames_dir / f"frame_{f_i:04d}.png")

        ja_w, _ = sf.read(str(root / e0.ja_audio_path), dtype="float32")
        bgm_w, _ = sf.read(str(root / (e0.bgm_sfx_path or e0.ja_audio_path)), dtype="float32")
        mixed_orig = np.clip(ja_w + bgm_w, -0.98, 0.98)
        mix_wav_path = root / "demo_japanese_mix.wav"
        sf.write(str(mix_wav_path), mixed_orig, sample_rate, subtype="PCM_16")

        demo_mp4 = root / "demo_japanese_anime.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(video_fps),
                "-i", str(frames_dir / "frame_%04d.png"),
                "-i", str(mix_wav_path),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                str(demo_mp4),
            ],
            check=True,
        )

    return manifest_path
