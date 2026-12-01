"""CLI tool to ingest full-length dual-version (Japanese + Hindi) multi-vocal anime episodes into a ready-to-train CARBON-1 dataset."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json

from dubme_carbon.data.episode_ingestor import EpisodeDualTrackIngestor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest full-length Japanese + Hindi anime episode tracks into CARBON-1 training segments"
    )
    parser.add_argument(
        "--raw-episodes-dir",
        type=str,
        required=True,
        help="Root directory containing episode subfolders (each with ja_vocals.wav & hi_vocals.wav)",
    )
    parser.add_argument(
        "--output-dataset-dir",
        type=str,
        required=True,
        help="Target directory for sliced WAVs, anime ROIs, and train_manifest.jsonl",
    )
    parser.add_argument("--series-prefix", type=str, default="anime", help="Prefix for clustered character IDs")
    parser.add_argument("--speaker-threshold", type=float, default=0.84, help="Cosine threshold for speaker clustering")
    args = parser.parse_args()

    ingestor = EpisodeDualTrackIngestor(speaker_cluster_threshold=args.speaker_threshold)
    report = ingestor.ingest_corpus(
        raw_episodes_root=args.raw_episodes_dir,
        output_dataset_dir=args.output_dataset_dir,
        series_prefix=args.series_prefix,
    )
    print(json.dumps(asdict(report), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
