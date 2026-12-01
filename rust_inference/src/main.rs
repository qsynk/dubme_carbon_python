//! `carbon-infer` Production Rust CLI for Autonomous CPU / Low-End Edge Omni-Dubbing & Watermark Forensics.
//! Subcommands:
//!   - `dub`: Autonomous 24kHz dubbing (auto voice recognition + Japanese ASR + Hinglish script + CarbonSign!)
//!   - `dub-long`: Constant-RAM streaming dubber for up to 3+ hour WAV files (auto denoises, skips songs, writes SRT!)
//!   - `verify`: Detect & verify CarbonSign vocal signature on ANY edited, cut, or SFX-mixed WAV
//!   - `benchmark`: Benchmark CPU Real-Time Factor (RTF) for full autonomous synthesis & watermark detection

use dubme_carbon_rs::{read_wav_mono_f32, write_wav_pcm16, RustCarbonEngine};
use serde_json::json;
use std::env;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "Usage:
  carbon-infer dub --bundle <DIR> --ja-wav <WAV> --out <WAV> [--script <TEXT>] [--ja-text <TEXT>] [--char-id <ID>] [--denoise] [--skip-songs] [--sig-id <HEX>] [--steps <N>]
  carbon-infer dub-long --bundle <DIR> --in <WAV> --out <WAV> [--sig-id <HEX>] [--steps <N>] [--no-skip-songs]
  carbon-infer verify --bundle <DIR> --audio <WAV>
  carbon-infer benchmark --bundle <DIR> [--duration-sec <SEC>]"
    );
}

fn parse_u16_any(s: &str) -> u16 {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).unwrap_or(0x7A3)
    } else {
        s.parse::<u16>().unwrap_or(0x7A3)
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    let sub = args[1].as_str();
    let get_flag = |flag: &str| -> Option<String> {
        args.windows(2)
            .find(|w| w[0] == flag)
            .map(|w| w[1].clone())
    };

    match sub {
        "dub" => {
            let bundle = PathBuf::from(get_flag("--bundle").unwrap_or_else(|| {
                print_usage();
                process::exit(1);
            }));
            let ja_wav_path = PathBuf::from(get_flag("--ja-wav").unwrap_or_else(|| {
                print_usage();
                process::exit(1);
            }));
            let script = get_flag("--script");
            let ja_text = get_flag("--ja-text");
            let out_path = PathBuf::from(get_flag("--out").unwrap_or_else(|| "rust_dubbed.wav".to_string()));
            let char_id = get_flag("--char-id");
            let sig_id = get_flag("--sig-id").map(|s| parse_u16_any(&s));
            let steps = get_flag("--steps").and_then(|s| s.parse::<usize>().ok());
            let skip_songs = args.iter().any(|a| a == "--skip-songs");
            let denoise = args.iter().any(|a| a == "--denoise");

            let mut engine = RustCarbonEngine::load_bundle(&bundle).unwrap_or_else(|e| {
                eprintln!("Error loading bundle: {}", e);
                process::exit(1);
            });
            let (ja_wav, _sr) = read_wav_mono_f32(&ja_wav_path).unwrap_or_else(|e| {
                eprintln!("Error reading {}: {}", ja_wav_path.display(), e);
                process::exit(1);
            });

            let res = engine.dub_utterance_auto(
                &ja_wav,
                ja_text.as_deref(),
                script.as_deref(),
                char_id.as_deref(),
                "",
                None,
                sig_id,
                steps,
                skip_songs,
                denoise,
            );
            write_wav_pcm16(&out_path, &res.dubbed_wav, res.sample_rate as u32).unwrap_or_else(|e| {
                eprintln!("Error writing WAV: {}", e);
                process::exit(1);
            });

            println!("{}", serde_json::to_string_pretty(&res).unwrap());
        }
        "dub-long" => {
            let bundle = PathBuf::from(get_flag("--bundle").unwrap_or_else(|| {
                print_usage();
                process::exit(1);
            }));
            let in_path = PathBuf::from(get_flag("--in").unwrap_or_else(|| {
                print_usage();
                process::exit(1);
            }));
            let out_path = PathBuf::from(get_flag("--out").unwrap_or_else(|| "rust_long_master.wav".to_string()));
            let sig_id = get_flag("--sig-id").map(|s| parse_u16_any(&s));
            let steps = get_flag("--steps").and_then(|s| s.parse::<usize>().ok());
            let skip_songs = !args.iter().any(|a| a == "--no-skip-songs");

            let mut engine = RustCarbonEngine::load_bundle(&bundle).unwrap_or_else(|e| {
                eprintln!("Error loading bundle: {}", e);
                process::exit(1);
            });
            let rep = engine
                .dub_long_wav_file(&in_path, &out_path, sig_id, steps, skip_songs)
                .unwrap_or_else(|e| {
                    eprintln!("Error in dub-long: {}", e);
                    process::exit(1);
                });
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        }
        "verify" => {
            let bundle = PathBuf::from(get_flag("--bundle").unwrap_or_else(|| {
                print_usage();
                process::exit(1);
            }));
            let audio_path = PathBuf::from(get_flag("--audio").unwrap_or_else(|| {
                print_usage();
                process::exit(1);
            }));

            let engine = RustCarbonEngine::load_bundle(&bundle).unwrap_or_else(|e| {
                eprintln!("Error loading bundle: {}", e);
                process::exit(1);
            });
            let (wav, _sr) = read_wav_mono_f32(&audio_path).unwrap_or_else(|e| {
                eprintln!("Error reading {}: {}", audio_path.display(), e);
                process::exit(1);
            });

            let t0 = Instant::now();
            let rep = engine.verify_watermark(&wav);
            let detect_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let out_json = json!({
                "is_watermarked": rep.is_watermarked,
                "overall_probability": rep.overall_probability,
                "crc_verified": rep.crc_verified,
                "magic_byte": format!("0x{:02x}", rep.magic_byte),
                "model_version": rep.model_version,
                "signature_id": format!("0x{:03x}", rep.signature_id),
                "max_sync_z_score": rep.max_sync_z_score,
                "localized_segments_sec": rep.localized_segments_sec,
                "detect_latency_ms": (detect_ms * 100.0).round() / 100.0,
            });
            println!("{}", serde_json::to_string_pretty(&out_json).unwrap());
        }
        "benchmark" => {
            let bundle = PathBuf::from(get_flag("--bundle").unwrap_or_else(|| {
                print_usage();
                process::exit(1);
            }));
            let dur_sec: f32 = get_flag("--duration-sec")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(5.0);

            let mut engine = RustCarbonEngine::load_bundle(&bundle).unwrap_or_else(|e| {
                eprintln!("Error loading bundle: {}", e);
                process::exit(1);
            });
            let n_samples = ((dur_sec * (engine.dsp.sample_rate as f32)).round() as usize).max(12000);
            let synth_ja: Vec<f32> = (0..n_samples)
                .map(|i| {
                    let t = (i as f32) / 24000.0;
                    0.35 * (2.0 * std::f32::consts::PI * 165.0 * t).sin()
                        + 0.15 * (2.0 * std::f32::consts::PI * 330.0 * t).sin()
                })
                .collect();

            // Benchmark FULL autonomous pipeline (auto voice recognition + Japanese ASR + Hinglish Script LM + Vocoder + CarbonSign!)
            let dub_res = engine.dub_utterance_auto(
                &synth_ja,
                None,
                None,
                None,
                "",
                None,
                Some(0x7A3),
                None,
                false,
                true,
            );
            let t_det = Instant::now();
            let ver_res = engine.verify_watermark(&dub_res.dubbed_wav);
            let det_ms = t_det.elapsed().as_secs_f64() * 1000.0;

            let summary = json!({
                "preset": engine.preset_name,
                "utterance_duration_sec": dur_sec,
                "auto_character_id": dub_res.character_id,
                "auto_ja_transcript": dub_res.ja_transcript,
                "auto_hinglish_script": dub_res.hinglish_script,
                "dub_synthesis_ms": dub_res.elapsed_ms,
                "dub_real_time_factor": dub_res.real_time_factor,
                "speedup_vs_realtime": (1.0 / dub_res.real_time_factor * 100.0).round() / 100.0,
                "watermark_snr_db": dub_res.watermark_snr_db,
                "watermark_detect_ms": (det_ms * 100.0).round() / 100.0,
                "watermark_verified": ver_res.crc_verified,
                "decoded_signature_id": format!("0x{:03x}", ver_res.signature_id),
            });
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        }
        _ => {
            print_usage();
            process::exit(1);
        }
    }
}
