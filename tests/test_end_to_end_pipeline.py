from pathlib import Path
from torch.utils.data import DataLoader

from dubme_carbon.config import CarbonModelConfig, TrainingConfig
from dubme_carbon.data.dataset import AnimeDubbingDataset, collate_dubbing_batch
from dubme_carbon.data.schema import validate_manifest
from dubme_carbon.data.synthetic_builder import build_synthetic_dubbing_dataset
from dubme_carbon.models.carbon_system import CarbonDubbingSystem
from dubme_carbon.pipeline.dubbing_pipeline import AnimeVideoDubbingPipeline, CueSegment
from dubme_carbon.training.trainer import CarbonTrainer


def test_full_from_scratch_training_rust_export_and_anime_video_dubbing(tmp_path: Path):
    # 1. Generate synthetic multi-character parallel Japanese->Hinglish anime dataset + MP4
    data_dir = tmp_path / "dataset"
    cfg = CarbonModelConfig.nano_cpu()
    manifest_path = build_synthetic_dubbing_dataset(
        data_dir,
        num_segments=6,
        roi_size=cfg.anime_vision.roi_size,
        render_demo_mp4=True,
    )

    # 2. Validate dataset schema & segment length rules
    val_report = validate_manifest(manifest_path)
    assert len(val_report.errors) == 0
    assert val_report.valid_segments == 6
    assert val_report.optimal_window_ratio == 1.0
    assert val_report.unique_characters == 3

    # 3. Train CARBON-1 from scratch across all 7 modules & verify convergence!
    system = CarbonDubbingSystem(cfg)
    dataset = AnimeDubbingDataset(
        manifest_path=manifest_path,
        processor=system.processor,
        roi_size=cfg.anime_vision.roi_size,
    )
    loader = DataLoader(dataset, batch_size=3, shuffle=True, collate_fn=collate_dubbing_batch)
    trainer = CarbonTrainer(
        system=system,
        train_cfg=TrainingConfig(learning_rate=8e-4, num_epochs=4, checkpoint_dir=str(tmp_path / "ckpts")),
        device="cpu",
    )
    rust_bundle_dir = tmp_path / "rust_bundle"
    history = trainer.fit(loader, num_epochs=4, export_rust_dir=rust_bundle_dir)
    assert history[-1]["total"] < history[0]["total"], f"Expected training loss to drop: {history}"
    assert (rust_bundle_dir / "carbon_model.safetensors").exists()
    assert (rust_bundle_dir / "tokenizer_g2p.json").exists()
    assert (rust_bundle_dir / "voice_vault" / "vault_meta.json").exists()

    # 4. Reload exported bundle & run full Video Dubbing Pipeline on the Japanese Anime MP4!
    reloaded = CarbonDubbingSystem.from_rust_bundle(rust_bundle_dir)
    assert len(reloaded.voice_vault.profiles) == 3

    pipeline = AnimeVideoDubbingPipeline(reloaded)
    out_mp4 = tmp_path / "dubbed_hindi_anime.mp4"
    report = pipeline.dub_video(
        input_video_path=data_dir / "demo_japanese_anime.mp4",
        output_video_path=out_mp4,
        clean_bgm_sfx_wav=data_dir / "bgm_sfx" / "ep01_sc01_turn000.wav",
        cues=[
            CueSegment(
                start_sec=0.0,
                end_sec=3.2,
                ja_transcript="待って！それは絶対に無理だ、隊長！",
                override_hinglish_script="Ruko! Yeh bilkul impossible hai, captain!",
                character_id="char_ren",
            )
        ],
        signature_id=0x3C7,
    )

    assert report.output_video_path.exists()
    assert report.output_video_path.stat().st_size > 1000
    assert report.segments[0].character_id == "char_ren"
    assert report.segments[0].english_code_switch_ratio > 0.15

    # Both the BGM-mixed master track AND the 0.95s cut slice must pass CarbonSign CRC verification!
    assert report.master_watermark_check.is_watermarked is True
    assert report.master_watermark_check.crc_verified is True
    assert report.master_watermark_check.signature_id == 0x3C7
    assert report.sliced_cut_watermark_check.is_watermarked is True
    assert report.sliced_cut_watermark_check.signature_id == 0x3C7
