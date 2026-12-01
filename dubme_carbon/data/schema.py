"""
500-Hour Studio Anime Dubbing Dataset Schema & Segment Validator
================================================================
Defines the canonical JSONL manifest schema, segment duration rules:
  - Hard bounds: [1.2s, 15.0s]
  - Optimal sweet-spot range: [3.0s, 12.0s] (target mean: 5.5s - 7.5s)
and corpus quality statistics for 500+ hour Japanese -> Hindi/Hinglish training.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional
import soundfile as sf


MIN_SEGMENT_SEC: float = 1.2
MAX_SEGMENT_SEC: float = 15.0
OPTIMAL_MIN_SEC: float = 3.0
OPTIMAL_MAX_SEC: float = 12.0


@dataclass
class DubbingManifestEntry:
    segment_id: str
    episode_id: str
    scene_id: str
    turn_index: int
    character_id: str
    ja_audio_path: str
    hi_audio_path: str
    duration_sec: float
    ja_transcript: str
    hi_hinglish_transcript: str
    emotion: str = "neutral"
    style: str = "natural_hinglish"          # pure_hindi | natural_hinglish | urban_hinglish
    scene_context: str = ""
    bgm_sfx_path: Optional[str] = None
    anime_roi_video_path: Optional[str] = None
    mouth_flap_states: Optional[List[int]] = None  # Optional pre-extracted 24fps flap labels [0..4]

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: Dict) -> "DubbingManifestEntry":
        return cls(**d)


@dataclass
class DatasetValidationReport:
    total_segments: int = 0
    valid_segments: int = 0
    total_hours: float = 0.0
    mean_duration_sec: float = 0.0
    optimal_window_ratio: float = 0.0
    unique_characters: int = 0
    unique_episodes: int = 0
    hinglish_code_switched_ratio: float = 0.0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def validate_manifest(
    manifest_path: str | Path,
    dataset_root: Optional[str | Path] = None,
    check_audio_headers: bool = True,
) -> DatasetValidationReport:
    """Validate a JSONL dubbing manifest against CARBON-1's 500-hour studio specifications."""
    manifest_file = Path(manifest_path)
    root = Path(dataset_root) if dataset_root is not None else manifest_file.parent
    report = DatasetValidationReport()

    if not manifest_file.exists():
        report.errors.append(f"Manifest file not found: {manifest_file}")
        return report

    durations: List[float] = []
    optimal_count = 0
    chars = set()
    episodes = set()
    cs_count = 0

    with manifest_file.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            report.total_segments += 1
            try:
                raw = json.loads(line)
                entry = DubbingManifestEntry.from_dict(raw)
            except Exception as exc:
                report.errors.append(f"Line {line_no}: Invalid JSON schema ({exc})")
                continue

            if entry.duration_sec < MIN_SEGMENT_SEC or entry.duration_sec > MAX_SEGMENT_SEC:
                report.errors.append(
                    f"Segment {entry.segment_id}: duration {entry.duration_sec:.2f}s outside hard bounds "
                    f"[{MIN_SEGMENT_SEC}s, {MAX_SEGMENT_SEC}s]"
                )
                continue

            if OPTIMAL_MIN_SEC <= entry.duration_sec <= OPTIMAL_MAX_SEC:
                optimal_count += 1
            else:
                report.warnings.append(
                    f"Segment {entry.segment_id}: duration {entry.duration_sec:.2f}s outside optimal sweet spot "
                    f"[{OPTIMAL_MIN_SEC}s, {OPTIMAL_MAX_SEC}s]"
                )

            ja_p = root / entry.ja_audio_path
            hi_p = root / entry.hi_audio_path
            if not ja_p.exists():
                report.errors.append(f"Segment {entry.segment_id}: missing ja_audio_path {ja_p}")
                continue
            if not hi_p.exists():
                report.errors.append(f"Segment {entry.segment_id}: missing hi_audio_path {hi_p}")
                continue

            if check_audio_headers:
                ja_info = sf.info(str(ja_p))
                hi_info = sf.info(str(hi_p))
                if abs(ja_info.duration - hi_info.duration) > 0.35:
                    report.warnings.append(
                        f"Segment {entry.segment_id}: JA ({ja_info.duration:.2f}s) and HI ({hi_info.duration:.2f}s) "
                        f"differ by >0.35s — trim silence so lip-flap timelines match!"
                    )

            report.valid_segments += 1
            durations.append(entry.duration_sec)
            chars.add(entry.character_id)
            episodes.add(entry.episode_id)
            # Check if transcript mixes Devanagari + Latin or uses Hinglish keywords
            has_ascii = any("a" <= ch.lower() <= "z" for ch in entry.hi_hinglish_transcript)
            if has_ascii or entry.style != "pure_hindi":
                cs_count += 1

    if durations:
        total_sec = sum(durations)
        report.total_hours = round(total_sec / 3600.0, 4)
        report.mean_duration_sec = round(total_sec / len(durations), 3)
        report.optimal_window_ratio = round(optimal_count / len(durations), 4)
        report.hinglish_code_switched_ratio = round(cs_count / len(durations), 4)
    report.unique_characters = len(chars)
    report.unique_episodes = len(episodes)
    return report
