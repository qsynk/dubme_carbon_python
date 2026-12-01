"""
CLI to train CARBON-1 from scratch on either a 500-hour studio manifest
or an auto-generated synthetic multi-character parallel anime dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from dubme_carbon.config import CarbonModelConfig, TrainingConfig
from dubme_carbon.data.dataset import AnimeDubbingDataset, collate_dubbing_batch
from dubme_carbon.data.synthetic_builder import build_synthetic_dubbing_dataset
from dubme_carbon.models.carbon_system import CarbonDubbingSystem
from dubme_carbon.training.trainer import CarbonTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CARBON-1 Anime Dubbing Model from Scratch")
    parser.add_argument("--manifest", type=str, default="", help="Path to train_manifest.jsonl")
    parser.add_argument(
        "--preset",
        type=str,
        default="nano_cpu",
        choices=["nano_cpu", "base_lowgpu", "studio_500h"],
        help="Model capacity preset",
    )
    parser.add_argument("--config-yaml", type=str, default="", help="Optional custom YAML config path")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--export-rust-dir", type=str, default="checkpoints/rust_bundle")
    parser.add_argument("--synthetic-out", type=str, default="synthetic_demo_data")
    args = parser.parse_args()

    if args.config_yaml:
        model_cfg = CarbonModelConfig.from_yaml(args.config_yaml)
    elif args.preset == "nano_cpu":
        model_cfg = CarbonModelConfig.nano_cpu()
    elif args.preset == "studio_500h":
        model_cfg = CarbonModelConfig.studio_500h()
    else:
        model_cfg = CarbonModelConfig.base_lowgpu()

    manifest_path = Path(args.manifest) if args.manifest else None
    if manifest_path is None or not manifest_path.exists():
        print(f"[CARBON-1] Building synthetic multi-character parallel anime dataset in {args.synthetic_out}...")
        manifest_path = build_synthetic_dubbing_dataset(
            args.synthetic_out,
            num_segments=12,
            roi_size=model_cfg.anime_vision.roi_size,
            render_demo_mp4=True,
        )

    system = CarbonDubbingSystem(model_cfg)
    param_counts = system.count_parameters()
    print(f"[CARBON-1] Initialized `{model_cfg.preset_name}` from scratch | Params: {json.dumps(param_counts)}")

    dataset = AnimeDubbingDataset(
        manifest_path=manifest_path,
        processor=system.processor,
        sample_rate=model_cfg.dsp.sample_rate,
        roi_size=model_cfg.anime_vision.roi_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_dubbing_batch,
    )

    train_cfg = TrainingConfig(
        learning_rate=args.lr,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
    )
    trainer = CarbonTrainer(system=system, train_cfg=train_cfg, device=args.device)
    history = trainer.fit(loader, num_epochs=args.epochs, export_rust_dir=args.export_rust_dir)
    for row in history:
        print(f"  Epoch {int(row['epoch']):02d} | " + " | ".join(f"{k}={v:.4f}" for k, v in row.items() if k != "epoch"))
    print(f"[CARBON-1] Saved checkpoint -> {args.checkpoint_dir}/carbon_latest.pt")
    print(f"[CARBON-1] Exported Rust Safetensors bundle -> {args.export_rust_dir}")


if __name__ == "__main__":
    main()
