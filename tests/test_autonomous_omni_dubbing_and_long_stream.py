import json
from pathlib import Path
import subprocess
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from dubme_carbon.config import CarbonModelConfig, TrainingConfig
from dubme_carbon.data.dataset import AnimeDubbingDataset, collate_dubbing_batch
from dubme_carbon.data.episode_ingestor import EpisodeDualTrackIngestor
from dubme_carbon.data.synthetic_builder import CHARACTER_SPECS, build_synthetic_dubbing_dataset, synthesize_formant_speech
from dubme_carbon.models.carbon_system import CarbonDubbingSystem
from dubme_carbon.pipeline.dubbing_pipeline import AnimeVideoDubbingPipeline
from dubme_carbon.training.trainer import CarbonTrainer


def _make_op_song(sr: int = 24000, dur_sec: float = 3.6) -> np.ndarray:
    t = np.arange(int(sr * dur_sec), dtype=np.float32) / float(sr)
    notes = [261.63, 329.63, 392.00]
    phase = np.zeros_like(t)
    cur = 0.0
    for i in range(t.size):
        f0 = notes[min(len(notes) - 1, int((i / t.size) * len(notes)))]
        cur += 2.0 * np.pi * f0 / float(sr)
        phase[i] = cur
    sig = sum((0.20 / k) * np.sin(k * phase) for k in range(1, 7))
    return (sig * 0.8).astype(np.float32)


def test_autonomous_voice_rec_asr_script_denoiser_and_long_streaming(tmp_path: Path):
    """
    End-to-End Verification of Unified 8-Expert CARBON-1 Omni-Dubbing:
      1. Joint training of Denoiser + SpeakerVault + BilingualConformerASR + ScriptLM + OTCFM + Vocos + CarbonSign
      2. Zero-hint, zero-text autonomous dubbing in BOTH Python and Native Rust (recognizes voice, transcribes JA, creates Hinglish script!)
      3. Multi-window streaming long-audio dubbing (removes BGM/noise, skips OP song, writes .srt, preserves watermark!)
      4. Raw audio-only dual-track episode ingestion + training readiness (no .srt required!)
    """
    cfg = CarbonModelConfig.nano_cpu()
    data_dir = tmp_path / "data"
    manifest = build_synthetic_dubbing_dataset(
        data_dir, num_segments=6, roi_size=cfg.anime_vision.roi_size, render_demo_mp4=False
    )

    system = CarbonDubbingSystem(cfg)
    ds = AnimeDubbingDataset(manifest, system.processor, roi_size=cfg.anime_vision.roi_size)
    loader = DataLoader(ds, batch_size=3, shuffle=True, collate_fn=collate_dubbing_batch)

    bundle_dir = tmp_path / "omni_bundle"
    trainer = CarbonTrainer(
        system,
        TrainingConfig(learning_rate=8e-4, num_epochs=5, checkpoint_dir=str(tmp_path / "ckpt")),
        device="cpu",
    )
    hist = trainer.fit(loader, num_epochs=5, export_rust_dir=bundle_dir)
    assert "denoiser" in hist[-1] and "conformer_asr" in hist[-1]

    # 1. Autonomous Python Dubbing: give ONLY noisy+BGM Japanese audio (NO char_id, NO ja_transcript, NO script!)
    kaido_wav, sr = sf.read(str(data_dir / "ja_vocals" / "ep01_sc01_turn002.wav"), dtype="float32")
    t_ax = np.arange(kaido_wav.size, dtype=np.float32) / float(sr)
    noisy_kaido = np.clip(
        kaido_wav + 0.05 * np.sin(2.0 * np.pi * 220.0 * t_ax) + 0.02 * np.random.default_rng(7).normal(size=kaido_wav.size),
        -0.98,
        0.98,
    ).astype(np.float32)

    auto_out = system.dub_segment(
        ja_vocals_24k=torch.from_numpy(noisy_kaido),
        ja_transcript=None,
        override_hinglish_script=None,
        character_id_hint=None,
        retarget_video_lips=False,
        denoise_input=True,
    )
    assert auto_out.voice_recognized is True
    assert auto_out.character_id == "char_kaido", f"Expected auto voice recognition of char_kaido, got {auto_out.character_id}"
    assert len(auto_out.ja_transcript) > 0, "Expected automatic Japanese ASR transcript"
    assert len(auto_out.hinglish_script) > 0, "Expected autonomous Hinglish dubbing script"
    assert system.verify_vocal_signature(auto_out.dubbed_vocals_24k).crc_verified

    # 2. Multi-window Long-Audio Streaming Pipeline (with OP song + BGM/noise + multiple characters!)
    op_song = _make_op_song(sr=sr, dur_sec=3.6)
    aki_wav, _ = sf.read(str(data_dir / "ja_vocals" / "ep01_sc01_turn001.wav"), dtype="float32")
    sil = np.zeros(int(sr * 0.9), dtype=np.float32)
    long_track = np.concatenate([op_song, sil, kaido_wav, sil, aki_wav, sil, kaido_wav])
    t_long = np.arange(long_track.size, dtype=np.float32) / float(sr)
    bgm_bed = (0.04 * np.sin(2.0 * np.pi * 196.0 * t_long)).astype(np.float32)
    # Add BGM bed under speech (keep OP song loud & musical at start)
    bgm_bed[: op_song.size] = 0.0
    long_mix = np.clip(long_track + bgm_bed, -0.98, 0.98)

    long_in_wav = tmp_path / "long_episode_with_bgm_and_op.wav"
    long_out_wav = tmp_path / "long_dubbed_master.wav"
    sf.write(str(long_in_wav), long_mix, sr, subtype="PCM_16")

    pipe = AnimeVideoDubbingPipeline(system)
    long_rep = pipe.dub_long_audio(
        input_media_path=long_in_wav,
        output_master_wav_path=long_out_wav,
        skip_songs=True,
        window_sec=9.0,  # Force multi-window chunk streaming!
    )
    assert long_out_wav.exists() and long_rep.srt_script_path.exists()
    assert len(long_rep.skipped_song_intervals_sec) >= 1, "Expected OP song to be skipped automatically"
    assert len(long_rep.cues) >= 2, "Expected dialogue turns to be auto-transcribed & dubbed"
    assert long_rep.master_watermark_check.is_watermarked
    assert long_rep.sliced_cut_watermark_check.is_watermarked

    # 3. Native Rust Autonomous Dubbing (ZERO --script, ZERO --ja-text, ZERO --char-id!) + Rust `dub-long`!
    repo_root = Path(__file__).resolve().parent.parent
    rust_bin = repo_root / "rust_inference" / "target" / "release" / "carbon-infer"
    if rust_bin.exists():
        noisy_kaido_path = tmp_path / "noisy_kaido.wav"
        rust_auto_out = tmp_path / "rust_auto_dub.wav"
        sf.write(str(noisy_kaido_path), noisy_kaido, sr, subtype="PCM_16")

        proc = subprocess.run(
            [
                str(rust_bin),
                "dub",
                "--bundle", str(bundle_dir),
                "--ja-wav", str(noisy_kaido_path),
                "--denoise",
                "--out", str(rust_auto_out),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        r_meta = json.loads(proc.stdout)
        assert r_meta["voice_recognized"] is True
        assert r_meta["character_id"] == "char_kaido"
        assert len(r_meta["ja_transcript"]) > 0
        assert len(r_meta["hinglish_script"]) > 0

        rust_long_out = tmp_path / "rust_long_master.wav"
        proc_long = subprocess.run(
            [
                str(rust_bin),
                "dub-long",
                "--bundle", str(bundle_dir),
                "--in", str(long_in_wav),
                "--out", str(rust_long_out),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        rl_meta = json.loads(proc_long.stdout)
        assert rl_meta["num_dubbed_cues"] >= 2
        assert rl_meta["skipped_song_windows"] >= 1
        assert rl_meta["watermark_verified"] is True
        assert Path(rl_meta["srt_script_path"]).exists()

    # 4. Verify Raw Untitled Dual-Track Audio Ingestion (100h audio readiness without .srt!)
    raw_ep = tmp_path / "raw_100h" / "ep01"
    raw_ep.mkdir(parents=True, exist_ok=True)
    ja_u, _ = synthesize_formant_speech([0.2, 0.85, 0.3, 0.9, 0.2], 3.5, 142.0, CHARACTER_SPECS["char_ren"]["formants"], "neutral")  # type: ignore[arg-type]
    hi_u, _ = synthesize_formant_speech([0.2, 0.90, 0.25, 0.85, 0.2], 3.5, 142.0, CHARACTER_SPECS["char_ren"]["formants"], "neutral")  # type: ignore[arg-type]
    sf.write(str(raw_ep / "ja_vocals.wav"), ja_u, sr, subtype="PCM_16")
    sf.write(str(raw_ep / "hi_vocals.wav"), hi_u, sr, subtype="PCM_16")

    ing = EpisodeDualTrackIngestor()
    ing_rep = ing.ingest_corpus(tmp_path / "raw_100h", tmp_path / "proc_100h")
    assert ing_rep.total_segments == 1
    raw_ds = AnimeDubbingDataset(tmp_path / "proc_100h" / "train_manifest.jsonl", system.processor)
    raw_batch = collate_dubbing_batch([raw_ds[0]])
    step_metrics = trainer.train_step(raw_batch)
    assert np.isfinite(step_metrics["total"])
