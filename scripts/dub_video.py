"""End-to-End CLI to dub Japanese Anime Videos (.mp4) or 3+ Hour Long Audio Tracks into Hindi/Hinglish and verify CarbonSign."""

from __future__ import annotations

import argparse
import json
import soundfile as sf
import torch

from dubme_carbon.models.carbon_system import CarbonDubbingSystem
from dubme_carbon.pipeline.dubbing_pipeline import AnimeVideoDubbingPipeline, CueSegment


def main() -> None:
    sub = argparse.ArgumentParser(
        description="CARBON-1 Autonomous Anime Video & 3-Hour Long-Audio Omni-Dubbing CLI"
    )
    subparsers = sub.add_subparsers(dest="cmd", required=True)

    dub_p = subparsers.add_parser("dub", help="Dub a Japanese anime MP4 (short clip or 3h movie) into Hindi/Hinglish")
    dub_p.add_argument("--bundle", type=str, required=True, help="Path to exported bundle directory")
    dub_p.add_argument("--input-video", type=str, required=True)
    dub_p.add_argument("--output-video", type=str, required=True)
    dub_p.add_argument("--ja-text", type=str, default=None, help="Optional override; otherwise auto-transcribed by ConformerASR")
    dub_p.add_argument("--hinglish-script", type=str, default=None, help="Optional override; otherwise auto-created by ScriptAdapterLM")
    dub_p.add_argument("--character-id", type=str, default=None, help="Optional hint; otherwise auto-recognized by CharacterVoiceVault")
    dub_p.add_argument("--signature-id", type=lambda x: int(x, 0), default=0x7A3)
    dub_p.add_argument("--no-skip-songs", action="store_true", help="Disable automatic OP/ED/insert-song bypass")

    aud_p = subparsers.add_parser(
        "dub-audio",
        help="Stream-dub a long audio/movie track up to 3+ hours (auto-denoises BGM/noise, skips songs, recognizes voices, transcribes & scripts!)",
    )
    aud_p.add_argument("--bundle", type=str, required=True)
    aud_p.add_argument("--input-audio", type=str, required=True, help="Input WAV/MP3/FLAC/M4A/MP4 up to 3+ hours")
    aud_p.add_argument("--output-audio", type=str, required=True, help="Output master dubbed WAV")
    aud_p.add_argument("--bgm-wav", type=str, default=None, help="Optional pre-isolated BGM/SFX stem")
    aud_p.add_argument("--style", type=str, default="natural_hinglish")
    aud_p.add_argument("--signature-id", type=lambda x: int(x, 0), default=0x7A3)
    aud_p.add_argument("--no-skip-songs", action="store_true")

    ver_p = subparsers.add_parser("verify", help="Verify CarbonSign vocal watermark in any audio WAV")
    ver_p.add_argument("--bundle", type=str, required=True)
    ver_p.add_argument("--audio", type=str, required=True)

    args = sub.parse_args()
    system = CarbonDubbingSystem.from_rust_bundle(args.bundle)

    if args.cmd == "dub":
        pipe = AnimeVideoDubbingPipeline(system)
        cues = None
        if args.ja_text or args.hinglish_script or args.character_id:
            cues = [
                CueSegment(
                    start_sec=0.0,
                    end_sec=14400.0,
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
                    "srt_script": str(report.srt_script_path) if report.srt_script_path else "",
                    "num_dubbed_segments": len(report.segments),
                    "skipped_song_intervals_sec": report.skipped_song_intervals_sec,
                    "character_id": report.segments[0].character_id if report.segments else "",
                    "voice_recognized": report.segments[0].voice_recognized if report.segments else False,
                    "speaker_f0_hz": round(report.segments[0].speaker_f0_hz, 2) if report.segments else 0.0,
                    "ja_transcript": report.segments[0].ja_transcript if report.segments else "",
                    "hinglish_script": report.segments[0].hinglish_script if report.segments else "",
                    "watermark_snr_db": report.segments[0].watermark_snr_db if report.segments else 0.0,
                    "master_watermark_verified": report.master_watermark_check.is_watermarked if report.master_watermark_check else False,
                    "master_crc_verified": report.master_watermark_check.crc_verified if report.master_watermark_check else False,
                    "master_signature_id": hex(report.master_watermark_check.signature_id) if report.master_watermark_check else "0x0",
                    "sliced_0.95s_cut_verified": report.sliced_cut_watermark_check.is_watermarked if report.sliced_cut_watermark_check else False,
                    "sliced_0.95s_signature_id": hex(report.sliced_cut_watermark_check.signature_id) if report.sliced_cut_watermark_check else "0x0",
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.cmd == "dub-audio":
        pipe = AnimeVideoDubbingPipeline(system)
        rep = pipe.dub_long_audio(
            input_media_path=args.input_audio,
            output_master_wav_path=args.output_audio,
            clean_bgm_sfx_wav=args.bgm_wav,
            style=args.style,
            signature_id=args.signature_id,
            skip_songs=not args.no_skip_songs,
        )
        print(
            json.dumps(
                {
                    "output_master_wav": str(rep.output_master_wav_path),
                    "watermarked_vocals_wav": str(rep.watermarked_vocals_wav_path),
                    "isolated_bgm_wav": str(rep.isolated_bgm_wav_path),
                    "srt_script": str(rep.srt_script_path),
                    "duration_sec": rep.duration_sec,
                    "num_dubbed_cues": len(rep.cues),
                    "skipped_song_intervals_sec": rep.skipped_song_intervals_sec,
                    "master_watermark_verified": rep.master_watermark_check.is_watermarked,
                    "sliced_0.95s_cut_verified": rep.sliced_cut_watermark_check.is_watermarked,
                    "sample_cues": [
                        {
                            "start": c.start_sec,
                            "end": c.end_sec,
                            "character_id": c.character_id,
                            "voice_recognized": c.voice_recognized,
                            "ja_transcript": c.ja_transcript,
                            "hinglish_script": c.hinglish_script,
                        }
                        for c in rep.cues[:5]
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.cmd == "verify":
        wav_np, _ = sf.read(args.audio, dtype="float32")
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
