import json
from pathlib import Path
import subprocess
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from dubme_carbon.config import CarbonModelConfig, TrainingConfig
from dubme_carbon.data.dataset import AnimeDubbingDataset, collate_dubbing_batch
from dubme_carbon.data.synthetic_builder import CHARACTER_SPECS, build_synthetic_dubbing_dataset, synthesize_formant_speech
from dubme_carbon.models.carbon_system import CarbonDubbingSystem
from dubme_carbon.training.trainer import CarbonTrainer


def test_multi_speaker_voice_cloning_and_voice_differentiation_python_and_rust(tmp_path: Path):
    """
    Verify that CARBON-1:
      1. Clones each character's original Japanese vocal register & timbre into Hindi/Hinglish
      2. Clearly differentiates distinct voices (Kaido 104Hz vs Ren 142Hz vs Aki 238Hz)
         in BOTH Python and native Rust inference!
    """
    cfg = CarbonModelConfig.nano_cpu()
    data_dir = tmp_path / "data"
    manifest = build_synthetic_dubbing_dataset(
        data_dir, num_segments=6, roi_size=cfg.anime_vision.roi_size, render_demo_mp4=False
    )

    system = CarbonDubbingSystem(cfg)
    ds = AnimeDubbingDataset(manifest, system.processor, roi_size=cfg.anime_vision.roi_size)
    loader = DataLoader(ds, batch_size=3, shuffle=True, collate_fn=collate_dubbing_batch)

    bundle_dir = tmp_path / "bundle"
    trainer = CarbonTrainer(
        system,
        TrainingConfig(learning_rate=8e-4, num_epochs=4, checkpoint_dir=str(tmp_path / "ckpt")),
        device="cpu",
    )
    trainer.fit(loader, num_epochs=4, export_rust_dir=bundle_dir)
    system.eval()

    # 1. Verify CharacterVoiceVault differentiated all 3 speakers with distinct centroids & F0 registers
    assert set(system.voice_vault.profiles.keys()) == {"char_kaido", "char_ren", "char_aki"}
    c_kaido = system.voice_vault.profiles["char_kaido"].centroid
    c_aki = system.voice_vault.profiles["char_aki"].centroid
    inter_sim = float(torch.dot(c_kaido, c_aki).item())
    assert inter_sim < 0.75, f"Distinct voices Kaido (bass) & Aki (soprano) must be separated, got cos={inter_sim:.3f}"

    # 2. Synthesize the EXACT SAME Hinglish line with all 3 characters' Japanese reference voices
    #    and verify synthesized Hindi pitch registers preserve Kaido < Ren < Aki!
    script = "Ruko! Hamara plan abhi bilkul ready hai!"
    measured_f0 = {}
    for cid in ("char_kaido", "char_ren", "char_aki"):
        spec = CHARACTER_SPECS[cid]
        ja_np, _ = synthesize_formant_speech(
            phoneme_apertures=[0.1, 0.85, 0.25, 0.9, 0.2, 0.85, 0.1],
            duration_sec=3.2,
            base_f0=float(spec["base_f0"]),  # type: ignore[arg-type]
            formants=spec["formants"],       # type: ignore[arg-type]
            emotion="neutral",
            sample_rate=24000,
            seed=301,
        )
        out = system.dub_segment(
            ja_vocals_24k=torch.from_numpy(ja_np),
            override_hinglish_script=script,
            character_id_hint=cid,
            retarget_video_lips=False,
        )
        lf0, voiced, _ = system.dsp.extract_f0_and_energy(out.dubbed_vocals_24k.unsqueeze(0))
        assert (voiced > 0.5).any(), f"Expected voiced speech for {cid}"
        med_hz = float(torch.exp(lf0[voiced > 0.5].median()).item())
        measured_f0[cid] = med_hz

    assert measured_f0["char_kaido"] < measured_f0["char_ren"] < measured_f0["char_aki"], (
        f"Expected cloned Hindi vocal pitch ordering Kaido < Ren < Aki, got {measured_f0}"
    )
    assert measured_f0["char_aki"] - measured_f0["char_kaido"] > 55.0

    # 3. Verify Rust inference ALSO preserves speaker differentiation & F0 register!
    repo_root = Path(__file__).resolve().parent.parent
    rust_bin = repo_root / "rust_inference" / "target" / "release" / "carbon-infer"
    if rust_bin.exists():
        kaido_ja = data_dir / "ja_vocals" / "ep01_sc01_turn002.wav"  # char_kaido
        aki_ja = data_dir / "ja_vocals" / "ep01_sc01_turn001.wav"    # char_aki
        r_kaido = tmp_path / "r_kaido.wav"
        r_aki = tmp_path / "r_aki.wav"

        p1 = subprocess.run(
            [str(rust_bin), "dub", "--bundle", str(bundle_dir), "--ja-wav", str(kaido_ja), "--script", script, "--char-id", "char_kaido", "--out", str(r_kaido)],
            capture_output=True, text=True, check=True,
        )
        p2 = subprocess.run(
            [str(rust_bin), "dub", "--bundle", str(bundle_dir), "--ja-wav", str(aki_ja), "--script", script, "--char-id", "char_aki", "--out", str(r_aki)],
            capture_output=True, text=True, check=True,
        )
        m1 = json.loads(p1.stdout)
        m2 = json.loads(p2.stdout)
        assert m2["speaker_f0_hz"] > m1["speaker_f0_hz"] + 60.0

        w1, _ = sf.read(str(r_kaido), dtype="float32")
        w2, _ = sf.read(str(r_aki), dtype="float32")
        lf1, v1, _ = system.dsp.extract_f0_and_energy(torch.from_numpy(w1).unsqueeze(0))
        lf2, v2, _ = system.dsp.extract_f0_and_energy(torch.from_numpy(w2).unsqueeze(0))
        hz1 = float(torch.exp(lf1[v1 > 0.5].median()).item())
        hz2 = float(torch.exp(lf2[v2 > 0.5].median()).item())
        assert hz2 > hz1 + 45.0, f"Rust vocoder must differentiate Aki ({hz2:.1f}Hz) vs Kaido ({hz1:.1f}Hz)"
