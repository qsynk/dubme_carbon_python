"""Configuration dataclasses for all CARBON-1 Unified Omni-Dubbing modules, training, and presets."""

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
class VocalDenoiserConfig:
    """Expert 0: Streaming Neural Vocal Isolator, BGM/SFX Separator & Denoiser."""
    mel_channels: int = 80
    n_fft: int = 960
    hidden_dim: int = 96
    num_layers: int = 3
    chunk_sec: float = 20.0   # Constant-memory O(1) chunk streaming for up to 3+ hour movies!
    overlap_sec: float = 2.0


@dataclass
class SpeakerVaultConfig:
    """Expert 1: Disentangled Seiyuu Timbre & Emotion Encoder + Auto Voice Recognition Vault."""
    mel_channels: int = 80
    hidden_dim: int = 192
    speaker_dim: int = 128
    emotion_dim: int = 128
    num_emotion_archetypes: int = 8   # Neutral, Genki/Happy, Battle/Angry, Sad, Shock, Whisper, Smug, Panic
    num_layers: int = 4
    ema_momentum: float = 0.85        # Persistent CharacterVoiceVault EMA centroid update
    similarity_threshold: float = 0.76


@dataclass
class ConformerASRConfig:
    """Expert 2: SOTA Bilingual (Japanese + Hindi/Hinglish) Macaron Conformer-CTC Speech Recognizer."""
    mel_channels: int = 80
    d_model: int = 192
    n_heads: int = 4
    num_layers: int = 4
    conv_kernel_size: int = 15
    ffn_mult: int = 4
    dropout: float = 0.1


@dataclass
class AnimeVisionConfig:
    """Expert 3: 2D Anime Mouth-Flap Detector & Cel-Preserving Lip Retargeter."""
    roi_size: int = 64
    num_flap_classes: int = 5         # CLOSED, HALF_OPEN, OPEN, WIDE_SHOUT, CLENCHED_SMILE
    vision_dim: int = 96
    retarget_channels: int = 48
    video_fps: float = 24.0


@dataclass
class ScriptAdapterConfig:
    """Expert 4: Multimodal Audio+Text+Speaker+Emotion Hinglish Dubbing Script Creator LM."""
    src_vocab_size: int = 640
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
    """Expert 5: Flap-Locked Duration & Speaker-F0-Anchored Prosody Planner."""
    phoneme_vocab_size: int = 160
    num_visemes: int = 12
    d_model: int = 192
    conv_layers: int = 4
    kernel_size: int = 5
    dropout: float = 0.1
    flap_lock_weight: float = 0.65    # Weight for aligning open vowels to open anime mouth flaps


@dataclass
class AcousticCFMConfig:
    """Expert 6: 4-Step Optimal-Transport Conditional Flow Matching Acoustic Synthesizer."""
    mel_dim: int = 80
    cond_dim: int = 192
    hidden_dim: int = 192
    num_blocks: int = 4
    n_heads: int = 4
    sigma_min: float = 1e-4
    default_ode_steps: int = 4        # Fast 4-step Optimal-Transport solver for CPU/Low-GPU


@dataclass
class VocosConfig:
    """Expert 7: AdaLN-Zero Speaker-Conditioned 24kHz NSF-Fourier Studio Vocoder."""
    mel_dim: int = 80
    hidden_dim: int = 256
    intermediate_dim: int = 512
    speaker_cond_dim: int = 128
    num_layers: int = 6
    n_fft: int = 960
    hop_length: int = 240
    use_harmonic_excitation: bool = True


@dataclass
class CarbonSignConfig:
    """
    Expert 8: Imperceptible, cut-resistant, SFX-resilient vocal signature watermark.
    32-bit CRC-protected payload + 8-bit Barker preamble = 40 slots.
    Embedded via P=9600 (0.40s @ 24kHz) orthonormal upper-presence comb + neural shaper.
    """
    sample_rate: int = 24000
    n_fft: int = 960
    hop_length: int = 240
    band_bin_start: int = 26
    band_bin_end: int = 154
    preamble_bits: Tuple[int, ...] = (1, 1, 1, 0, 0, 1, 0, 1)
    magic_byte: int = 0xCB            # 'CB' = Carbon signature magic header
    model_version: int = 1            # 4-bit version
    default_signature_id: int = 0x7A3 # 12-bit project/generation ID
    hidden_dim: int = 96
    embed_strength: float = 0.085     # Calibrated under psychoacoustic mask for ~31-35 dB SNR
    seed: int = 20261201


@dataclass
class CarbonModelConfig:
    preset_name: str = "carbon_base_lowgpu"
    dsp: AudioDSPConfig = field(default_factory=AudioDSPConfig)
    denoiser: VocalDenoiserConfig = field(default_factory=VocalDenoiserConfig)
    speaker_vault: SpeakerVaultConfig = field(default_factory=SpeakerVaultConfig)
    asr: ConformerASRConfig = field(default_factory=ConformerASRConfig)
    anime_vision: AnimeVisionConfig = field(default_factory=AnimeVisionConfig)
    script_adapter: ScriptAdapterConfig = field(default_factory=ScriptAdapterConfig)
    prosody_planner: ProsodyPlannerConfig = field(default_factory=ProsodyPlannerConfig)
    acoustic_cfm: AcousticCFMConfig = field(default_factory=AcousticCFMConfig)
    vocos: VocosConfig = field(default_factory=VocosConfig)
    watermark: CarbonSignConfig = field(default_factory=CarbonSignConfig)

    @classmethod
    def nano_cpu(cls) -> "CarbonModelConfig":
        """Ultra-compact omni-config for fast unit tests, CI smoke training, and ultra-low-power CPUs."""
        return cls(
            preset_name="carbon_nano_cpu",
            denoiser=VocalDenoiserConfig(hidden_dim=48, num_layers=2),
            speaker_vault=SpeakerVaultConfig(hidden_dim=96, speaker_dim=64, emotion_dim=64, num_layers=2),
            asr=ConformerASRConfig(d_model=96, n_heads=4, num_layers=2, conv_kernel_size=15),
            anime_vision=AnimeVisionConfig(roi_size=48, vision_dim=64, retarget_channels=32),
            script_adapter=ScriptAdapterConfig(src_vocab_size=640, tgt_vocab_size=768, d_model=96, n_heads=4, enc_layers=2, dec_layers=2),
            prosody_planner=ProsodyPlannerConfig(d_model=96, conv_layers=3),
            acoustic_cfm=AcousticCFMConfig(cond_dim=96, hidden_dim=96, num_blocks=3, n_heads=4, default_ode_steps=4),
            vocos=VocosConfig(hidden_dim=128, intermediate_dim=256, speaker_cond_dim=64, num_layers=4),
            watermark=CarbonSignConfig(hidden_dim=64),
        )

    @classmethod
    def base_lowgpu(cls) -> "CarbonModelConfig":
        """Balanced studio omni-config (~15M params) running fast on 4GB-8GB GPUs and modern CPUs."""
        return cls(preset_name="carbon_base_lowgpu")

    @classmethod
    def studio_500h(cls) -> "CarbonModelConfig":
        """High-capacity 100h-500h studio omni-dubbing training config (~98M params)."""
        return cls(
            preset_name="carbon_studio_500h",
            denoiser=VocalDenoiserConfig(hidden_dim=192, num_layers=4),
            speaker_vault=SpeakerVaultConfig(hidden_dim=320, speaker_dim=256, emotion_dim=256, num_layers=6),
            asr=ConformerASRConfig(d_model=384, n_heads=6, num_layers=8, conv_kernel_size=15),
            anime_vision=AnimeVisionConfig(roi_size=96, vision_dim=160, retarget_channels=64),
            script_adapter=ScriptAdapterConfig(
                src_vocab_size=8192, tgt_vocab_size=12288, d_model=384, n_heads=6, enc_layers=6, dec_layers=6
            ),
            prosody_planner=ProsodyPlannerConfig(d_model=384, conv_layers=6),
            acoustic_cfm=AcousticCFMConfig(cond_dim=384, hidden_dim=384, num_blocks=8, n_heads=6, default_ode_steps=6),
            vocos=VocosConfig(hidden_dim=512, intermediate_dim=1536, speaker_cond_dim=256, num_layers=8),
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
            denoiser=VocalDenoiserConfig(**raw.get("denoiser", {})),
            speaker_vault=SpeakerVaultConfig(**raw.get("speaker_vault", {})),
            asr=ConformerASRConfig(**raw.get("asr", {})),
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
