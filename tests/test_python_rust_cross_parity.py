import json
from pathlib import Path
import subprocess
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from dubme_carbon.config import CarbonModelConfig, TrainingConfig
from dubme_carbon.data.dataset import AnimeDubbingDataset, collate_dubbing_batch
from dubme_carbon.data.synthetic_builder import build_synthetic_dubbing_dataset
from dubme_carbon.models.carbon_system import CarbonDubbingSystem
from dubme_carbon.training.trainer import CarbonTrainer


def test_python_and_rust_bidirectional_dubbing_and_cut_watermark_parity(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    rust_bin = repo_root / "rust_inference" / "target" / "release" / "carbon-infer"
    assert rust_bin.exists(), "Rust binary carbon-infer must be compiled in release mode"

    # 1. Train CARBON-1 briefly from scratch & export Safetensors bundle for Rust
    cfg = CarbonModelConfig.nano_cpu()
    data_dir = tmp_path / "mini_data"
    manifest = build_synthetic_dubbing_dataset(
        data_dir, num_segments=4, roi_size=cfg.anime_vision.roi_size, render_demo_mp4=False
    )
    system = CarbonDubbingSystem(cfg)
    ds = AnimeDubbingDataset(manifest, system.processor, roi_size=cfg.anime_vision.roi_size)
    loader = DataLoader(ds, batch_size=2, shuffle=True, collate_fn=collate_dubbing_batch)

    bundle_dir = tmp_path / "bundle"
    trainer = CarbonTrainer(
        system,
        TrainingConfig(learning_rate=8e-4, num_epochs=3, checkpoint_dir=str(tmp_path / "ckpt")),
        device="cpu",
    )
    trainer.fit(loader, num_epochs=3, export_rust_dir=bundle_dir)
    system.eval()

    ja_wav_path = data_dir / "ja_vocals" / "ep01_sc01_turn000.wav"

    # 2. Run native Rust `carbon-infer dub` with custom signature 0x6D4
    rust_out_wav = tmp_path / "rust_dubbed.wav"
    dub_proc = subprocess.run(
        [
            str(rust_bin),
            "dub",
            "--bundle", str(bundle_dir),
            "--ja-wav", str(ja_wav_path),
            "--script", "Ruko! Yeh bilkul impossible hai, captain!",
            "--char-id", "char_ren",
            "--sig-id", "0x6D4",
            "--out", str(rust_out_wav),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dub_meta = json.loads(dub_proc.stdout)
    assert dub_meta["signature_id"] == 0x6D4
    assert dub_meta["character_id"] == "char_ren"
    assert dub_meta["watermark_snr_db"] > 28.0
    assert dub_meta["real_time_factor"] < 1.0  # Faster than real-time even on CPU!

    # 3. Verify Rust-generated WAV using Python's CarbonSign detector (even after SFX + 0.95s cut!)
    rust_audio, sr = sf.read(str(rust_out_wav), dtype="float32")
    t = np.arange(rust_audio.size, dtype=np.float32) / float(sr)
    sfx = 0.03 * np.sin(2.0 * np.pi * 210.0 * t) + 0.01 * np.random.default_rng(3).normal(
        size=rust_audio.size
    ).astype(np.float32)
    cut_sfx_slice = (rust_audio + sfx)[4321 : 4321 + int(0.95 * sr)]

    py_check = system.verify_vocal_signature(torch.from_numpy(cut_sfx_slice))
    assert py_check.is_watermarked is True
    assert py_check.crc_verified is True
    assert py_check.signature_id == 0x6D4

    # 4. Also verify Python-generated dubbed vocal cut using Rust `carbon-infer verify`!
    ja_np, _ = sf.read(str(ja_wav_path), dtype="float32")
    py_dub = system.dub_segment(
        ja_vocals_24k=torch.from_numpy(ja_np),
        override_hinglish_script="Abhi chalte hain! Kya tum ready ho?",
        character_id_hint="char_aki",
        signature_id=0x2B9,
        retarget_video_lips=False,
    )
    py_cut_path = tmp_path / "py_cut.wav"
    py_slice = py_dub.dubbed_vocals_24k[5119 : 5119 + int(0.95 * sr)].numpy()
    sf.write(str(py_cut_path), py_slice, 24000, subtype="PCM_16")

    ver_proc = subprocess.run(
        [
            str(rust_bin),
            "verify",
            "--bundle", str(bundle_dir),
            "--audio", str(py_cut_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    ver_meta = json.loads(ver_proc.stdout)
    assert ver_meta["is_watermarked"] is True
    assert ver_meta["crc_verified"] is True
    assert ver_meta["signature_id"] == "0x2b9"
