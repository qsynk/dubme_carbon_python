"""End-to-End CLI to dub a Japanese Anime MP4 into Hindi/Hinglish and verify CarbonSign watermarks."""

from __future__ import annotations

import argparse
import json
import soundfile as sf
import torch

from dubme_carbon.models.carbon_system import CarbonDubbingSystem
from dubme_carbon.pipeline.dubbing_pipeline import AnimeVideoDubbingPipeline, CueSegment


def main() -> None:
    sub = argparse.ArgumentParser(description="CARBON-1 Anime Video Dubbing & Watermark Verification CLI")
    subparsers = sub.add_subparsers(dest="cmd", required=True)

    dub_p = subparsers.add_parser("dub", help="Dub a Japanese anime MP4 into Hindi/Hinglish")
    dub_p.add_argument("--bundle", type=str, required=True, help="Path to exported bundle directory")
    dub_p.add_argument("--input-video", type=str, required=True)
    dub_p.add_argument("--output-video", type=str, required=True)
    dub_p.add_argument("--ja-text", type=str, default=None)
    dub_p.add_argument("--hinglish-script", type=str, default=None)
    dub_p.add_argument("--character-id", type=str, default=None)
    dub_p.add_argument("--signature-id", type=lambda x: int(x, 0), default=0x7A3)
    dub_p.add_argument(
        "--no-skip-songs",
        action="store_true",
        help="Disable automatic OP/ED/insert-song detection & passthrough",
    )

    ver_p = subparsers.add_parser("verify", help="Verify CarbonSign vocal watermark in any audio WAV")
    ver_p.add_argument("--bundle", type=str, required=True)
    ver_p.add_argument("--audio", type=str, required=True)

    args = sub.parse_args()
    system = CarbonDubbingSystem.from_rust_bundle(args.bundle)

    if args.cmd == "dub":
        pipe = AnimeVideoDubbingPipeline(system)
        cues = None
        if args.ja_text or args.hinglish_script or args.character_id:
            # Dub full clip with provided metadata cue
            cues = [
                CueSegment(
                    start_sec=0.0,
                    end_sec=600.0,
                    ja_transcript=args.ja_text,
                    override_hinglish_script=args.hinglish_script,
                    character_id=args.character_id,
                )
            ]
        report = pipe.dub_video(
            input_video_path=args.input_video,
            output_video_path=args.output_video,
            cues=cues,
            signature_id=args.signature_id,
            skip_songs=not args.no_skip_songs,
        )
        print(
            json.dumps(
                {
                    "output_video": str(report.output_video_path),
                    "num_dubbed_segments": len(report.segments),
                    "skipped_song_intervals_sec": report.skipped_song_intervals_sec,
                    "character_id": report.segments[0].character_id if report.segments else "",
                    "speaker_f0_hz": round(report.segments[0].speaker_f0_hz, 2) if report.segments else 0.0,
                    "hinglish_script": report.segments[0].hinglish_script if report.segments else "",
                    "watermark_snr_db": report.segments[0].watermark_snr_db if report.segments else 0.0,
                    "master_watermark_verified": report.master_watermark_check.is_watermarked if report.master_watermark_check else False,
                    "master_crc_verified": report.master_watermark_check.crc_verified if report.master_watermark_check else False,
                    "master_signature_id": hex(report.master_watermark_check.signature_id) if report.master_watermark_check else "0x0",
                    "sliced_0.95s_cut_verified": report.sliced_cut_watermark_check.is_watermarked if report.sliced_cut_watermark_check else False,
                    "sliced_0.95s_signature_id": hex(report.sliced_cut_watermark_check.signature_id) if report.sliced_cut_watermark_check else "0x0",
                },
                indent=2,
            )
        )
    elif args.cmd == "verify":
        wav_np, sr = sf.read(args.audio, dtype="float32")
        if wav_np.ndim == 2:
            wav_np = wav_np.mean(axis=-1)
        wav = torch.from_numpy(wav_np)
        res = system.verify_vocal_signature(wav)
        print(
            json.dumps(
                {
                    "is_watermarked": res.is_watermarked,
                    "probability": res.overall_probability,
                    "crc_verified": res.crc_verified,
                    "magic_byte": hex(res.magic_byte),
                    "model_version": res.model_version,
                    "signature_id": hex(res.signature_id),
                    "localized_segments_sec": res.localized_segments_sec,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
