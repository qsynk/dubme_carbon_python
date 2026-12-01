"""Configuration dataclasses for all CARBON-1 modules, training, and presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple
import yaml


@dataclass
class AudioDSPConfig:
    sample_rate: int = 24000
    n_fft: int = 960          # 40ms window at 24kHz -> 481 frequency bins
    hop_length: int = 240     # 10ms hop (100 Hz frame rate, divides 24fps/12fps cleanly!)
    win_length: int = 960
    n_mels: int = 80
    fmin: float = 40.0
    fmax: float = 11800.0
    f0_min: float = 65.0
    f0_max: float = 950.0     # Covers high-pitched anime female seiyuu & battle shouts


@dataclass
class SpeakerVaultConfig:
    mel_channels: int = 80
    hidden_dim: int = 192
    speaker_dim: int = 128
    emotion_dim: int = 128
    num_emotion_archetypes: int = 8   # Neutral, Genki/Happy, Battle/Angry, Sad, Shock, Whisper, Smug, Panic
    num_layers: int = 4
    ema_momentum: float = 0.85        # Persistent CharacterVoiceVault EMA centroid update
    similarity_threshold: float = 0.78


@dataclass
class AnimeVisionConfig:
    roi_size: int = 64
    num_flap_classes: int = 5         # CLOSED, HALF_OPEN, OPEN, WIDE_SHOUT, CLENCHED_SMILE
    vision_dim: int = 96
    retarget_channels: int = 48
    video_fps: float = 24.0


@dataclass
class ScriptAdapterConfig:
    src_vocab_size: int = 512
    tgt_vocab_size: int = 768
    d_model: int = 192
    n_heads: int = 4
    enc_layers: int = 3
    dec_layers: int = 3
    ffn_mult: int = 4
    dropout: float = 0.1
    max_seq_len: int = 256
    max_syllable_budget: int = 64


@dataclass
class ProsodyPlannerConfig:
    phoneme_vocab_size: int = 160
    num_visemes: int = 12
    d_model: int = 192
    conv_layers: int = 4
    kernel_size: int = 5
    dropout: float = 0.1
    flap_lock_weight: float = 0.65    # Weight for aligning open vowels to open anime mouth flaps


@dataclass
class AcousticCFMConfig:
    mel_dim: int = 80
    cond_dim: int = 192
    hidden_dim: int = 192
    num_blocks: int = 4
    n_heads: int = 4
    sigma_min: float = 1e-4
    default_ode_steps: int = 4        # Fast 4-step Optimal-Transport Midpoint/Euler solver for CPU/Low-GPU


@dataclass
class VocosConfig:
    mel_dim: int = 80
    hidden_dim: int = 256
    intermediate_dim: int = 512
    num_layers: int = 6
    n_fft: int = 960
    hop_length: int = 240
    use_harmonic_excitation: bool = True


@dataclass
class CarbonSignConfig:
    """
    Imperceptible, cut-resistant, SFX-resilient vocal signature watermark.
    32-bit CRC-protected payload + 8-bit Barker preamble = 40 slots.
    At 10ms hop (240 samples @ 24kHz), one full 40-bit ring takes 0.40s,
    so any >=0.45s cut vocal slice contains the full cyclic signature!
    """
    sample_rate: int = 24000
    n_fft: int = 960
    hop_length: int = 240
    band_bin_start: int = 26          # ~650 Hz (robust vocal formant band, above bass explosions)
    band_bin_end: int = 154           # ~3850 Hz (survives MP3/AAC/16kHz resampling & EQ)
    preamble_bits: Tuple[int, ...] = (1, 1, 1, 0, 0, 1, 0, 1)  # 8-bit sharp autocorrelation Barker-like sync
    magic_byte: int = 0xCB            # 'CB' = Carbon signature magic header
    model_version: int = 1            # 4-bit version
    default_signature_id: int = 0x7A3 # 12-bit project/generation ID
    hidden_dim: int = 96
    embed_strength: float = 0.085     # Calibrated under Bark psychoacoustic mask for ~38-42 dB SNR
    seed: int = 20261201


@dataclass
class CarbonModelConfig:
    preset_name: str = "carbon_base_lowgpu"
    dsp: AudioDSPConfig = field(default_factory=AudioDSPConfig)
    speaker_vault: SpeakerVaultConfig = field(default_factory=SpeakerVaultConfig)
    anime_vision: AnimeVisionConfig = field(default_factory=AnimeVisionConfig)
    script_adapter: ScriptAdapterConfig = field(default_factory=ScriptAdapterConfig)
    prosody_planner: ProsodyPlannerConfig = field(default_factory=ProsodyPlannerConfig)
    acoustic_cfm: AcousticCFMConfig = field(default_factory=AcousticCFMConfig)
    vocos: VocosConfig = field(default_factory=VocosConfig)
    watermark: CarbonSignConfig = field(default_factory=CarbonSignConfig)

    @classmethod
    def nano_cpu(cls) -> "CarbonModelConfig":
        """Ultra-compact config for fast unit tests, CI smoke training, and ultra-low-power CPUs."""
        return cls(
            preset_name="carbon_nano_cpu",
            speaker_vault=SpeakerVaultConfig(hidden_dim=96, speaker_dim=64, emotion_dim=64, num_layers=2),
            anime_vision=AnimeVisionConfig(roi_size=48, vision_dim=64, retarget_channels=32),
            script_adapter=ScriptAdapterConfig(d_model=96, n_heads=4, enc_layers=2, dec_layers=2),
            prosody_planner=ProsodyPlannerConfig(d_model=96, conv_layers=3),
            acoustic_cfm=AcousticCFMConfig(cond_dim=96, hidden_dim=96, num_blocks=3, n_heads=4, default_ode_steps=4),
            vocos=VocosConfig(hidden_dim=128, intermediate_dim=256, num_layers=4),
            watermark=CarbonSignConfig(hidden_dim=64),
        )

    @classmethod
    def base_lowgpu(cls) -> "CarbonModelConfig":
        """Balanced studio config (<45M params) running fast on 4GB-8GB GPUs and modern CPUs."""
        return cls(preset_name="carbon_base_lowgpu")

    @classmethod
    def studio_500h(cls) -> "CarbonModelConfig":
        """High-capacity 500-hour studio training config (~135M params)."""
        return cls(
            preset_name="carbon_studio_500h",
            speaker_vault=SpeakerVaultConfig(hidden_dim=320, speaker_dim=256, emotion_dim=256, num_layers=6),
            anime_vision=AnimeVisionConfig(roi_size=96, vision_dim=160, retarget_channels=64),
            script_adapter=ScriptAdapterConfig(
                src_vocab_size=8192, tgt_vocab_size=12288, d_model=384, n_heads=6, enc_layers=6, dec_layers=6
            ),
            prosody_planner=ProsodyPlannerConfig(d_model=384, conv_layers=6),
            acoustic_cfm=AcousticCFMConfig(cond_dim=384, hidden_dim=384, num_blocks=8, n_heads=6, default_ode_steps=6),
            vocos=VocosConfig(hidden_dim=512, intermediate_dim=1536, num_layers=8),
            watermark=CarbonSignConfig(hidden_dim=128),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CarbonModelConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls(
            preset_name=raw.get("preset_name", "custom"),
            dsp=AudioDSPConfig(**raw.get("dsp", {})),
            speaker_vault=SpeakerVaultConfig(**raw.get("speaker_vault", {})),
            anime_vision=AnimeVisionConfig(**raw.get("anime_vision", {})),
            script_adapter=ScriptAdapterConfig(**raw.get("script_adapter", {})),
            prosody_planner=ProsodyPlannerConfig(**raw.get("prosody_planner", {})),
            acoustic_cfm=AcousticCFMConfig(**raw.get("acoustic_cfm", {})),
            vocos=VocosConfig(**raw.get("vocos", {})),
            watermark=CarbonSignConfig(
                **{
                    k: (tuple(v) if k == "preamble_bits" else v)
                    for k, v in raw.get("watermark", {}).items()
                }
            ),
        )


@dataclass
class TrainingConfig:
    learning_rate: float = 3e-4
    watermark_lr: float = 5e-4
    weight_decay: float = 1e-2
    batch_size: int = 4
    grad_clip_norm: float = 1.0
    use_amp: bool = False
    num_epochs: int = 10
    log_every: int = 5
    checkpoint_dir: str = "checkpoints"
    seed: int = 42
