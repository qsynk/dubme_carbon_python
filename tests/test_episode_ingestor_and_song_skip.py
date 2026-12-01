import json
import math
from pathlib import Path
import subprocess
import numpy as np
import soundfile as sf
import torch

from dubme_carbon.config import CarbonModelConfig
from dubme_carbon.data.episode_ingestor import EpisodeDualTrackIngestor
from dubme_carbon.data.schema import validate_manifest
from dubme_carbon.data.synthetic_builder import CHARACTER_SPECS, synthesize_formant_speech
from dubme_carbon.dsp.song_detector import AnimeSongDetector
from dubme_carbon.models.carbon_system import CarbonDubbingSystem


def _synthesize_anime_op_song(duration_sec: float = 4.0, sr: int = 24000) -> np.ndarray:
    """Synthesize a sustained musical anime OP vocal melody holding discrete quantized notes (C4-E4-G4-A4)."""
    notes_hz = [261.63, 329.63, 392.00, 440.00]
    seg_n = int(round(duration_sec * sr / len(notes_hz)))
    chunks = []
    for f0 in notes_hz:
        t = np.arange(seg_n, dtype=np.float32) / float(sr)
        # Sustained steady musical note with subtle 5.5Hz vibrato (< 0.5% depth) + rich harmonics
        vib = 1.0 + 0.003 * np.sin(2.0 * math.pi * 5.5 * t)
        phase = 2.0 * math.pi * np.cumsum((f0 * vib) / float(sr))
        note = np.zeros(seg_n, dtype=np.float32)
        for k in range(1, 10):
            note += (0.35 / k) * np.sin(k * phase)
        chunks.append(note)
    song = np.concatenate(chunks, axis=0)
    return (song / (np.max(np.abs(song)) + 1e-6) * 0.55).astype(np.float32)


def test_anime_song_detector_and_full_episode_dual_track_ingestor(tmp_path: Path):
    sr = 24000
    detector = AnimeSongDetector()

    # 1. Verify AnimeSongDetector cleanly separates sustained singing (OP/ED) from spoken anime dialogue!
    op_song = _synthesize_anime_op_song(duration_sec=3.6, sr=sr)
    spoken_ren, _ = synthesize_formant_speech(
        phoneme_apertures=[0.0, 0.9, 0.0, 0.85, 0.0, 0.9, 0.0, 0.8, 0.0],
        duration_sec=3.6,
        base_f0=142.0,
        formants=(520.0, 1480.0, 2550.0),
        emotion="angry",
        sample_rate=sr,
        seed=5,
    )

    rep_song = detector.analyze(torch.from_numpy(op_song))
    rep_speech = detector.analyze(torch.from_numpy(spoken_ren))
    assert rep_song.is_predominantly_song is True
    assert len(rep_song.song_intervals_sec) >= 1
    assert rep_speech.is_predominantly_song is False

    # 2. Build a full multi-character dual-version episode (`ja_vocals.wav` + `hi_vocals.wav` + `.srt`)
    #    including:
    #      - 3.6s Anime OP Song at [0.0s .. 3.6s] (must be auto-excluded!)
    #      - 0.8s silence
    #      - Turn 1: Kaido (104 Hz deep voice, 3.5s)
    #      - 0.7s silence
    #      - Turn 2: Aki (238 Hz high female voice, 3.6s)
    #      - 0.7s silence
    #      - Turn 3: Kaido again (104 Hz deep voice, 3.5s -> must cluster with Turn 1!)
    ep_dir = tmp_path / "raw_episodes" / "series01_ep01"
    ep_dir.mkdir(parents=True, exist_ok=True)

    sil_800 = np.zeros(int(0.8 * sr), dtype=np.float32)
    sil_700 = np.zeros(int(0.7 * sr), dtype=np.float32)

    kaido_spec = CHARACTER_SPECS["char_kaido"]
    aki_spec = CHARACTER_SPECS["char_aki"]

    ja_t1, _ = synthesize_formant_speech([0.0, 0.8, 0.1, 0.9, 0.0, 0.85, 0.0], 3.5, 104.0, kaido_spec["formants"], "neutral", sr, 1)  # type: ignore[arg-type]
    hi_t1, _ = synthesize_formant_speech([0.0, 0.85, 0.1, 0.8, 0.0, 0.9, 0.0], 3.5, 104.0, kaido_spec["formants"], "neutral", sr, 2)  # type: ignore[arg-type]

    ja_t2, _ = synthesize_formant_speech([0.0, 0.9, 0.0, 0.85, 0.1, 0.9, 0.0], 3.6, 238.0, aki_spec["formants"], "shock", sr, 3)     # type: ignore[arg-type]
    hi_t2, _ = synthesize_formant_speech([0.0, 0.85, 0.0, 0.9, 0.1, 0.85, 0.0], 3.6, 238.0, aki_spec["formants"], "shock", sr, 4)    # type: ignore[arg-type]

    ja_t3, _ = synthesize_formant_speech([0.0, 0.8, 0.1, 0.85, 0.0, 0.9, 0.0], 3.5, 104.0, kaido_spec["formants"], "neutral", sr, 5)  # type: ignore[arg-type]
    hi_t3, _ = synthesize_formant_speech([0.0, 0.85, 0.1, 0.9, 0.0, 0.8, 0.0], 3.5, 104.0, kaido_spec["formants"], "neutral", sr, 6)  # type: ignore[arg-type]

    ja_ep = np.concatenate([op_song, sil_800, ja_t1, sil_700, ja_t2, sil_700, ja_t3, sil_800])
    # Add a +120ms broadcast lead offset to Hindi track to verify auto-alignment!
    lead_pad = np.zeros(int(0.12 * sr), dtype=np.float32)
    hi_ep = np.concatenate([lead_pad, op_song, sil_800, hi_t1, sil_700, hi_t2, sil_700, hi_t3, sil_800])

    sf.write(str(ep_dir / "ja_vocals.wav"), ja_ep, sr, subtype="PCM_16")
    sf.write(str(ep_dir / "hi_vocals.wav"), hi_ep, sr, subtype="PCM_16")

    # Write matching Hindi Hinglish SRT subtitles
    srt_text = """1
00:00:04,400 --> 00:00:07,900
Relax karo, hamara plan ready hai.

2
00:00:08,600 --> 00:00:12,200
Kya?! Power level tezi se badh raha hai!

3
00:00:12,900 --> 00:00:16,400
Abhi sab control mein hai, captain.
"""
    (ep_dir / "hi_subs.srt").write_text(srt_text, encoding="utf-8")

    out_ds = tmp_path / "processed_500h_ready"
    ingestor = EpisodeDualTrackIngestor(speaker_cluster_threshold=0.80)
    corpus_rep = ingestor.ingest_corpus(tmp_path / "raw_episodes", out_ds, series_prefix="hero")

    assert corpus_rep.episodes_processed == 1
    assert len(corpus_rep.episodes[0].excluded_song_intervals_sec) >= 1, "OP song must be auto-excluded!"
    assert corpus_rep.total_segments == 3, f"Expected 3 dialogue turns after OP song exclusion, got {corpus_rep.total_segments}"
    assert corpus_rep.unique_speakers == 2, f"Expected 2 distinct speakers (Kaido & Aki), got {corpus_rep.unique_speakers}"

    # Validate output manifest against strict studio bounds
    val_rep = validate_manifest(out_ds / "train_manifest.jsonl", dataset_root=out_ds)
    assert len(val_rep.errors) == 0
    assert val_rep.valid_segments == 3

    # 3. Verify Rust `--skip-songs` CLI flag automatically bypasses dubbing on an OP song WAV!
    repo_root = Path(__file__).resolve().parent.parent
    rust_bin = repo_root / "rust_inference" / "target" / "release" / "carbon-infer"
    if rust_bin.exists():
        bundle = tmp_path / "bundle"
        CarbonDubbingSystem(CarbonModelConfig.nano_cpu()).eval().export_rust_bundle(bundle)
        song_wav_path = tmp_path / "op_song.wav"
        out_song_path = tmp_path / "out_song.wav"
        sf.write(str(song_wav_path), op_song, sr, subtype="PCM_16")

        proc = subprocess.run(
            [
                str(rust_bin), "dub",
                "--bundle", str(bundle),
                "--ja-wav", str(song_wav_path),
                "--script", "Should be skipped!",
                "--skip-songs",
                "--out", str(out_song_path),
            ],
            capture_output=True, text=True, check=True,
        )
        res_meta = json.loads(proc.stdout)
        assert res_meta["skipped_as_song"] is True
        assert res_meta["character_id"] == "SONG_PASSTHROUGH"
