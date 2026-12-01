"""
DubMe Carbon (CARBON-1)
=======================
Cross-lingual Anime Realistic Bimodal Optimal-transport Network
for studio-grade Japanese -> Hindi/Hinglish video dubbing.
"""

from dubme_carbon.config import (
    AcousticCFMConfig,
    AnimeVisionConfig,
    AudioDSPConfig,
    CarbonModelConfig,
    CarbonSignConfig,
    ProsodyPlannerConfig,
    ScriptAdapterConfig,
    SpeakerVaultConfig,
    TrainingConfig,
    VocosConfig,
)

__version__ = "1.0.0"

__all__ = [
    "AudioDSPConfig",
    "SpeakerVaultConfig",
    "AnimeVisionConfig",
    "ScriptAdapterConfig",
    "ProsodyPlannerConfig",
    "AcousticCFMConfig",
    "VocosConfig",
    "CarbonSignConfig",
    "CarbonModelConfig",
    "TrainingConfig",
    "__version__",
]
