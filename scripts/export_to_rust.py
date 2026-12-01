"""Export a PyTorch CARBON-1 checkpoint (.pt) into a Rust-ready Safetensors inference bundle."""

from __future__ import annotations

import argparse
import torch

from dubme_carbon.config import (
    AcousticCFMConfig,
    AnimeVisionConfig,
    AudioDSPConfig,
    CarbonModelConfig,
    CarbonSignConfig,
    ConformerASRConfig,
    ProsodyPlannerConfig,
    ScriptAdapterConfig,
    SpeakerVaultConfig,
    VocalDenoiserConfig,
    VocosConfig,
)
from dubme_carbon.models.carbon_system import CarbonDubbingSystem


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CARBON-1 PyTorch checkpoint for Rust inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to carbon_latest.pt")
    parser.add_argument("--out-dir", type=str, required=True, help="Target Rust bundle directory")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    raw = ckpt["config"]
    wm_raw = dict(raw["watermark"])
    wm_raw["preamble_bits"] = tuple(wm_raw["preamble_bits"])
    cfg = CarbonModelConfig(
        preset_name=raw.get("preset_name", "exported"),
        dsp=AudioDSPConfig(**raw["dsp"]),
        denoiser=VocalDenoiserConfig(**raw.get("denoiser", {})),
        speaker_vault=SpeakerVaultConfig(**raw["speaker_vault"]),
        asr=ConformerASRConfig(**raw.get("asr", {})),
        anime_vision=AnimeVisionConfig(**raw["anime_vision"]),
        script_adapter=ScriptAdapterConfig(**raw["script_adapter"]),
        prosody_planner=ProsodyPlannerConfig(**raw["prosody_planner"]),
        acoustic_cfm=AcousticCFMConfig(**raw["acoustic_cfm"]),
        vocos=VocosConfig(**raw["vocos"]),
        watermark=CarbonSignConfig(**wm_raw),
    )
    system = CarbonDubbingSystem(cfg)
    system.load_state_dict(ckpt["model_state"], strict=True)
    out = system.export_rust_bundle(args.out_dir)
    print(f"[CARBON-1] Exported Rust Safetensors bundle -> {out}")


if __name__ == "__main__":
    main()
