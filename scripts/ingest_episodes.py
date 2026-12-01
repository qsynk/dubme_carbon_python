"""CLI tool to ingest 100h-500h full-length dual-version (Japanese + Hindi, up to 3h/track) anime episodes into CARBON-1."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json

from dubme_carbon.data.episode_ingestor import EpisodeDualTrackIngestor
from dubme_carbon.models.carbon_system import CarbonDubbingSystem


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest full-length Japanese + Hindi anime episode/movie tracks (up to 3+ hours each) into CARBON-1"
    )
    parser.add_argument(
        "--raw-episodes-dir",
        type=str,
        required=True,
        help="Root directory containing episode subfolders (each with ja_vocals.wav/ja_audio.wav & hi_vocals.wav/hi_audio.wav)",
    )
    parser.add_argument(
        "--output-dataset-dir",
        type=str,
        required=True,
        help="Target directory for denoised/sliced WAVs, anime ROIs, and train_manifest.jsonl",
    )
    parser.add_argument("--series-prefix", type=str, default="anime", help="Prefix for clustered character IDs")
    parser.add_argument("--speaker-threshold", type=float, default=0.84, help="Cosine threshold for speaker clustering")
    parser.add_argument(
        "--bundle",
        type=str,
        default=None,
        help="Optional trained CARBON-1 bundle directory for neural stem denoising & BilingualConformerASR transcription",
    )
    parser.add_argument("--no-denoise", action="store_true", help="Disable automatic BGM/noise removal on noisy tracks")
    parser.add_argument(
        "--auto-whisper",
        action="store_true",
        help="Use faster-whisper (if installed) to auto-transcribe untitled episodes",
    )
    args = parser.parse_args()

    system = CarbonDubbingSystem.from_rust_bundle(args.bundle) if args.bundle else None
    ingestor = EpisodeDualTrackIngestor(
        speaker_cluster_threshold=args.speaker_threshold,
        denoise_tracks=not args.no_denoise,
        carbon_system=system,
        auto_whisper=args.auto_whisper,
    )
    report = ingestor.ingest_corpus(
        raw_episodes_root=args.raw_episodes_dir,
        output_dataset_dir=args.output_dataset_dir,
        series_prefix=args.series_prefix,
    )
    print(json.dumps(asdict(report), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
