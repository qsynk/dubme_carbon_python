//! Unified Single-Model Multi-Expert Rust Omni-Dubbing & 3-Hour Streaming Engine (`RustCarbonEngine`).
//! Loads the exported Safetensors bundle from Python and executes end-to-end with ZERO external ML deps:
//!   Raw Japanese Audio (up to 3+ hours) -> Streaming Neural BGM/Noise Removal (`RustVocalDenoiser`) ->
//!   Automatic OP/ED Song Skip -> Automatic Voice Recognition (`RustVoiceVault`) ->
//!   Automatic Japanese Speech Transcription (`RustConformerASR`) ->
//!   Autonomous Hindi/Hinglish Dubbing Script Creation (`RustScriptAdapterLM`) ->
//!   4-Step OT-CFM + Speaker-Cloned 24kHz `RustCarbonVocos` -> Mandatory `CarbonSign` Watermark!

use crate::acoustic_vocoder::{
    RustCarbonVocos, RustOTCFMDecoder, RustProsodyPlanner, RustSpeakerEmotionEncoder,
};
use crate::asr_script::{RustConformerASR, RustScriptAdapterLM};
use crate::denoiser::RustVocalDenoiser;
use crate::dsp::AudioDsp;
use crate::nn::WeightStore;
use crate::tokenizer::HinglishRustTokenizer;
use crate::vault::RustVoiceVault;
use crate::watermark::{RustCarbonSign, RustWatermarkReport};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Deserialize, Debug)]
struct DspJson {
    sample_rate: usize,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
}

#[derive(Deserialize, Debug)]
struct DenoiserJson {
    hidden_dim: usize,
    num_layers: usize,
    n_fft: usize,
}

#[derive(Deserialize, Debug)]
struct SpeakerVaultJson {
    hidden_dim: usize,
    speaker_dim: usize,
    emotion_dim: usize,
    num_emotion_archetypes: usize,
    num_layers: usize,
}

#[derive(Deserialize, Debug)]
struct AsrJson {
    d_model: usize,
    n_heads: usize,
    num_layers: usize,
    conv_kernel_size: usize,
}

#[derive(Deserialize, Debug)]
struct ScriptAdapterJson {
    tgt_vocab_size: usize,
    d_model: usize,
    n_heads: usize,
    enc_layers: usize,
    dec_layers: usize,
    max_seq_len: usize,
    max_syllable_budget: usize,
}

#[derive(Deserialize, Debug)]
struct ProsodyJson {
    d_model: usize,
    conv_layers: usize,
    kernel_size: usize,
}

#[derive(Deserialize, Debug)]
struct AcousticJson {
    mel_dim: usize,
    cond_dim: usize,
    hidden_dim: usize,
    num_blocks: usize,
    n_heads: usize,
    default_ode_steps: usize,
}

#[derive(Deserialize, Debug)]
struct VocosJson {
    hidden_dim: usize,
    num_layers: usize,
    n_fft: usize,
    use_harmonic_excitation: bool,
}

#[derive(Deserialize, Debug)]
struct WatermarkJson {
    preamble_bits: Vec<u8>,
    magic_byte: u8,
    model_version: u8,
    default_signature_id: u16,
    embed_strength: f32,
}

#[derive(Deserialize, Debug)]
struct CarbonBundleConfig {
    preset_name: String,
    dsp: DspJson,
    denoiser: DenoiserJson,
    speaker_vault: SpeakerVaultJson,
    asr: AsrJson,
    script_adapter: ScriptAdapterJson,
    prosody_planner: ProsodyJson,
    acoustic_cfm: AcousticJson,
    vocos: VocosJson,
    watermark: WatermarkJson,
}

#[derive(Serialize, Clone, Debug)]
pub struct RustDubbingResult {
    pub preset_name: String,
    pub skipped_as_song: bool,
    pub song_probability: f32,
    pub character_id: String,
    pub voice_recognized: bool,
    pub voice_similarity: f32,
    pub speaker_f0_hz: f32,
    pub detected_emotion: String,
    pub ja_transcript: String,
    pub asr_confidence: f32,
    pub hinglish_script: String,
    pub syllable_count: usize,
    pub sample_rate: usize,
    pub num_samples: usize,
    pub audio_duration_sec: f32,
    pub elapsed_ms: f64,
    pub real_time_factor: f64,
    pub watermark_snr_db: f32,
    pub signature_id: u16,
    #[serde(skip)]
    pub dubbed_wav: Vec<f32>,
}

#[derive(Serialize, Clone, Debug)]
pub struct RustLongCueSummary {
    pub index: usize,
    pub start_sec: f32,
    pub end_sec: f32,
    pub character_id: String,
    pub voice_recognized: bool,
    pub speaker_f0_hz: f32,
    pub ja_transcript: String,
    pub hinglish_script: String,
}

#[derive(Serialize, Clone, Debug)]
pub struct RustLongDubReport {
    pub output_master_wav: String,
    pub output_vocals_wav: String,
    pub srt_script_path: String,
    pub duration_sec: f32,
    pub num_dubbed_cues: usize,
    pub skipped_song_windows: usize,
    pub elapsed_ms: f64,
    pub real_time_factor: f64,
    pub watermark_verified: bool,
    pub sample_cues: Vec<RustLongCueSummary>,
}

pub struct RustCarbonEngine {
    pub preset_name: String,
    pub default_ode_steps: usize,
    pub default_signature_id: u16,
    pub dsp: AudioDsp,
    pub tokenizer: HinglishRustTokenizer,
    pub vocal_denoiser: RustVocalDenoiser,
    pub voice_vault: RustVoiceVault,
    pub speaker_encoder: RustSpeakerEmotionEncoder,
    pub conformer_asr: RustConformerASR,
    pub script_lm: RustScriptAdapterLM,
    pub prosody_planner: RustProsodyPlanner,
    pub acoustic_cfm: RustOTCFMDecoder,
    pub vocoder: RustCarbonVocos,
    pub watermarker: RustCarbonSign,
}

impl RustCarbonEngine {
    pub fn load_bundle(bundle_dir: &Path) -> Result<Self, String> {
        let cfg_raw = fs::read_to_string(bundle_dir.join("carbon_config.json"))
            .map_err(|e| format!("Failed reading carbon_config.json: {}", e))?;
        let cfg: CarbonBundleConfig =
            serde_json::from_str(&cfg_raw).map_err(|e| format!("Config parse error: {}", e))?;

        let ws = WeightStore::load_safetensors(&bundle_dir.join("carbon_model.safetensors"))?;
        let mel_basis = ws.get("dsp.mel_basis")?.data.clone();
        let dsp = AudioDsp::new(
            cfg.dsp.sample_rate,
            cfg.dsp.n_fft,
            cfg.dsp.hop_length,
            cfg.dsp.n_mels,
            mel_basis,
        );

        let tokenizer = HinglishRustTokenizer::load_json(&bundle_dir.join("tokenizer_g2p.json"))?;
        let vocal_denoiser = RustVocalDenoiser::from_store(
            &ws,
            cfg.denoiser.hidden_dim,
            cfg.denoiser.num_layers,
            cfg.denoiser.n_fft,
        )?;
        let voice_vault = RustVoiceVault::load(&bundle_dir.join("voice_vault"), cfg.speaker_vault.speaker_dim)?;

        let speaker_encoder = RustSpeakerEmotionEncoder::from_store(
            &ws,
            cfg.speaker_vault.hidden_dim,
            cfg.speaker_vault.emotion_dim,
            cfg.speaker_vault.num_layers,
            cfg.speaker_vault.num_emotion_archetypes,
        )?;
        let conformer_asr = RustConformerASR::from_store(
            &ws,
            cfg.asr.d_model,
            cfg.asr.n_heads,
            cfg.asr.num_layers,
            cfg.asr.conv_kernel_size,
            cfg.script_adapter.d_model,
        )?;
        let script_lm = RustScriptAdapterLM::from_store(
            &ws,
            cfg.script_adapter.d_model,
            cfg.script_adapter.n_heads,
            cfg.script_adapter.enc_layers,
            cfg.script_adapter.dec_layers,
            cfg.script_adapter.tgt_vocab_size,
            cfg.script_adapter.max_seq_len,
            cfg.script_adapter.max_syllable_budget,
        )?;
        let prosody_planner = RustProsodyPlanner::from_store(
            &ws,
            cfg.prosody_planner.d_model,
            cfg.prosody_planner.conv_layers,
            cfg.prosody_planner.kernel_size,
        )?;
        let acoustic_cfm = RustOTCFMDecoder::from_store(
            &ws,
            cfg.acoustic_cfm.mel_dim,
            cfg.acoustic_cfm.cond_dim,
            cfg.acoustic_cfm.hidden_dim,
            cfg.acoustic_cfm.num_blocks,
            cfg.acoustic_cfm.n_heads,
        )?;
        let vocoder = RustCarbonVocos::from_store(
            &ws,
            cfg.vocos.hidden_dim,
            cfg.vocos.num_layers,
            cfg.vocos.n_fft,
            cfg.vocos.use_harmonic_excitation,
        )?;
        let watermarker = RustCarbonSign::from_store(
            &ws,
            cfg.watermark.preamble_bits,
            cfg.watermark.magic_byte,
            cfg.watermark.model_version,
            cfg.watermark.embed_strength,
        )?;

        Ok(Self {
            preset_name: cfg.preset_name,
            default_ode_steps: cfg.acoustic_cfm.default_ode_steps,
            default_signature_id: cfg.watermark.default_signature_id,
            dsp,
            tokenizer,
            vocal_denoiser,
            voice_vault,
            speaker_encoder,
            conformer_asr,
            script_lm,
            prosody_planner,
            acoustic_cfm,
            vocoder,
            watermarker,
        })
    }

    pub fn dub_utterance(
        &mut self,
        ja_ref_wav: &[f32],
        hinglish_script: &str,
        character_id_hint: Option<&str>,
        video_aperture_mel: Option<&[f32]>,
        signature_id: Option<u16>,
        ode_steps: Option<usize>,
    ) -> RustDubbingResult {
        let script_opt = if hinglish_script.trim().is_empty() {
            None
        } else {
            Some(hinglish_script)
        };
        self.dub_utterance_auto(
            ja_ref_wav,
            None,
            script_opt,
            character_id_hint,
            "",
            video_aperture_mel,
            signature_id,
            ode_steps,
            false,
            false,
        )
    }

    pub fn dub_utterance_ext(
        &mut self,
        ja_ref_wav: &[f32],
        hinglish_script: &str,
        character_id_hint: Option<&str>,
        video_aperture_mel: Option<&[f32]>,
        signature_id: Option<u16>,
        ode_steps: Option<usize>,
        skip_if_song: bool,
    ) -> RustDubbingResult {
        let script_opt = if hinglish_script.trim().is_empty() {
            None
        } else {
            Some(hinglish_script)
        };
        self.dub_utterance_auto(
            ja_ref_wav,
            None,
            script_opt,
            character_id_hint,
            "",
            video_aperture_mel,
            signature_id,
            ode_steps,
            skip_if_song,
            false,
        )
    }

    /// Full Autonomous SOTA Dubbing in Pure Rust:
    /// Denoise (optional) -> Song Check -> Auto Voice Recognition -> Auto Japanese ASR ->
    /// Auto Hinglish Dubbing Script Creation -> Speaker-Cloned 24kHz Vocoder -> Mandatory CarbonSign!
    #[allow(clippy::too_many_arguments)]
    pub fn dub_utterance_auto(
        &mut self,
        ja_input_wav: &[f32],
        ja_text_override: Option<&str>,
        hinglish_script_override: Option<&str>,
        character_id_hint: Option<&str>,
        scene_context: &str,
        video_aperture_mel: Option<&[f32]>,
        signature_id: Option<u16>,
        ode_steps: Option<usize>,
        skip_if_song: bool,
        denoise_input: bool,
    ) -> RustDubbingResult {
        let t0 = Instant::now();
        let target_samples = ja_input_wav.len();

        let clean_ja_vec;
        let ja_ref_wav: &[f32] = if denoise_input {
            let (v, _) = self.vocal_denoiser.separate_long(ja_input_wav, &self.dsp);
            clean_ja_vec = v;
            &clean_ja_vec
        } else {
            ja_input_wav
        };

        let (is_song, song_prob) = self.dsp.detect_song_prob(ja_ref_wav);
        if skip_if_song && is_song {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let dur_sec = (target_samples as f32) / (self.dsp.sample_rate as f32);
            return RustDubbingResult {
                preset_name: self.preset_name.clone(),
                skipped_as_song: true,
                song_probability: song_prob,
                character_id: "SONG_PASSTHROUGH".to_string(),
                voice_recognized: false,
                voice_similarity: 1.0,
                speaker_f0_hz: 0.0,
                detected_emotion: "song".to_string(),
                ja_transcript: String::new(),
                asr_confidence: 0.0,
                hinglish_script: "[SKIPPED_ANIME_SONG_OP_ED]".to_string(),
                syllable_count: 0,
                sample_rate: self.dsp.sample_rate,
                num_samples: target_samples,
                audio_duration_sec: (dur_sec * 1000.0).round() / 1000.0,
                elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
                real_time_factor: ((elapsed_ms / 1000.0) / (dur_sec.max(1e-4) as f64) * 10000.0).round() / 10000.0,
                watermark_snr_db: 0.0,
                signature_id: 0,
                dubbed_wav: ja_input_wav.to_vec(),
            };
        }

        let (ja_mel, t_mel) = self.dsp.wav_to_mel(ja_ref_wav);

        // 1. Extract Japanese prosody & median speaker baseline F0
        let (log_f0, voiced, log_energy, _) = self.dsp.extract_f0_and_energy(ja_ref_wav);
        let mut voiced_f0s: Vec<f32> = log_f0
            .iter()
            .zip(voiced.iter())
            .filter_map(|(&f, &v)| if v > 0.5 { Some(f) } else { None })
            .collect();
        voiced_f0s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mean_log_f0 = if !voiced_f0s.is_empty() {
            voiced_f0s[voiced_f0s.len() / 2]
        } else {
            5.22
        };
        let detected_f0_hz = mean_log_f0.exp();

        // 2. Automatic Voice Recognition & Emotion Extraction
        let (raw_spk, e_emo, emo_idx) = self.speaker_encoder.forward(&ja_mel, t_mel);
        let emo_tag = self
            .tokenizer
            .emotion_tags
            .get(emo_idx)
            .cloned()
            .unwrap_or_else(|| "neutral".to_string());

        let (matched_char_id, canonical_spk, voice_sim, char_f0_hz, voice_recognized) =
            self.voice_vault
                .match_or_remember(&raw_spk, character_id_hint, Some(detected_f0_hz));
        let spk_base_log_f0 = char_f0_hz.max(65.0).ln();

        // 3. Automatic Japanese Speech Transcription (`RustConformerASR`)
        let (asr_ja_text, audio_mem_tc, t_mem, asr_conf) =
            self.conformer_asr
                .transcribe_japanese(&ja_mel, t_mel, &self.tokenizer);
        let resolved_ja_text = match ja_text_override.filter(|s| !s.trim().is_empty()) {
            Some(s) => s.trim().to_string(),
            None => asr_ja_text,
        };

        // 4. Autonomous Hindi/Hinglish Dubbing Script Creation (`RustScriptAdapterLM`)
        let dur_sec = (target_samples as f32) / (self.dsp.sample_rate as f32);
        let syl_budget = ((dur_sec * 4.2).round() as usize).max(2);

        let (hinglish_text, pv) = match hinglish_script_override.filter(|s| !s.trim().is_empty()) {
            Some(s) => {
                let txt = s.trim().to_string();
                let pv_s = self.tokenizer.text_to_phonemes(&txt);
                (txt, pv_s)
            }
            None => self.script_lm.generate_dub_script(
                &self.tokenizer,
                &resolved_ja_text,
                &e_emo,
                &canonical_spk,
                &audio_mem_tc,
                t_mem,
                syl_budget,
                "natural_hinglish",
                &emo_tag,
                scene_context,
            ),
        };

        let mean_en: f32 = log_energy.iter().sum::<f32>() / (t_mel.max(1) as f32);
        let std_en: f32 = (log_energy
            .iter()
            .map(|e| (e - mean_en) * (e - mean_en))
            .sum::<f32>()
            / (t_mel.max(1) as f32))
            .sqrt()
            + 1e-4;

        let mut ja_prosody_3ch = vec![0.0f32; 3 * t_mel];
        for t in 0..t_mel {
            ja_prosody_3ch[t] = (log_f0[t] - mean_log_f0) * voiced[t];
            ja_prosody_3ch[t_mel + t] = voiced[t];
            ja_prosody_3ch[2 * t_mel + t] = (log_energy[t] - mean_en) / std_en;
        }

        // 5. Flap-Locked Duration & Speaker-F0-Anchored Prosody Planner
        let (acoustic_cond, pred_log_f0, _durations) = self.prosody_planner.forward(
            &pv.phoneme_ids,
            &pv.viseme_ids,
            &pv.aperture_targets,
            &canonical_spk,
            &e_emo,
            t_mel,
            &ja_prosody_3ch,
            spk_base_log_f0,
            video_aperture_mel,
        );

        // 6. 4-Step Optimal-Transport Flow Matching Acoustic Synthesis
        let steps = ode_steps.unwrap_or(self.default_ode_steps);
        let synth_mel = self.acoustic_cfm.synthesize(
            &acoustic_cond,
            &canonical_spk,
            &e_emo,
            t_mel,
            steps,
            0.667,
        );

        // 7. Speaker-Conditioned CarbonVocos NSF-Fourier Vocoder -> 24kHz Waveform
        let mut clean_wav = self.vocoder.synthesize(
            &synth_mel,
            &pred_log_f0,
            &canonical_spk,
            t_mel,
            target_samples,
            &self.dsp,
        );

        let rms = (clean_wav.iter().map(|v| v * v).sum::<f32>() / (target_samples.max(1) as f32) + 1e-8).sqrt();
        if rms > 1e-5 {
            let scale = 0.14 / rms;
            for v in &mut clean_wav {
                *v = (*v * scale).clamp(-0.98, 0.98);
            }
        }

        // 8. MANDATORY CarbonSign Imperceptible Vocal Signature Embedding!
        let sig_id = signature_id.unwrap_or(self.default_signature_id) & 0xFFF;
        let (watermarked_wav, snr_db) = self.watermarker.embed(&clean_wav, sig_id, &self.dsp);

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rtf = (elapsed_ms / 1000.0) / (dur_sec.max(1e-4) as f64);

        RustDubbingResult {
            preset_name: self.preset_name.clone(),
            skipped_as_song: false,
            song_probability: song_prob,
            character_id: matched_char_id,
            voice_recognized,
            voice_similarity: (voice_sim * 10000.0).round() / 10000.0,
            speaker_f0_hz: (char_f0_hz * 100.0).round() / 100.0,
            detected_emotion: emo_tag,
            ja_transcript: resolved_ja_text,
            asr_confidence: (asr_conf * 10000.0).round() / 10000.0,
            hinglish_script: hinglish_text,
            syllable_count: pv.syllable_count,
            sample_rate: self.dsp.sample_rate,
            num_samples: watermarked_wav.len(),
            audio_duration_sec: (dur_sec * 1000.0).round() / 10000.0,
            elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
            real_time_factor: (rtf * 10000.0).round() / 10000.0,
            watermark_snr_db: (snr_db * 100.0).round() / 100.0,
            signature_id: sig_id,
            dubbed_wav: watermarked_wav,
        }
    }

    /// Constant-Memory Streaming Long-Audio Omni-Dubber in Pure Rust (supports 3+ hour WAVs!).
    pub fn dub_long_wav_file(
        &mut self,
        in_wav_path: &Path,
        out_master_path: &Path,
        signature_id: Option<u16>,
        ode_steps: Option<usize>,
        skip_songs: bool,
    ) -> Result<RustLongDubReport, String> {
        let t_start = Instant::now();
        let mut reader = hound::WavReader::open(in_wav_path)
            .map_err(|e| format!("Failed opening {}: {}", in_wav_path.display(), e))?;
        let spec_in = reader.spec();
        let ch = spec_in.channels.max(1) as usize;
        let in_sr = spec_in.sample_rate as usize;
        let out_sr = self.dsp.sample_rate;

        let stem = out_master_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("dubbed_long");
        let parent = out_master_path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        let vocals_path = parent.join(format!("{}_vocals_watermarked.wav", stem));
        let srt_path = out_master_path.with_extension("srt");

        let out_spec = hound::WavSpec {
            channels: 1,
            sample_rate: out_sr as u32,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w_mst = hound::WavWriter::create(out_master_path, out_spec).map_err(|e| e.to_string())?;
        let mut w_voc = hound::WavWriter::create(&vocals_path, out_spec).map_err(|e| e.to_string())?;

        // Stream in 30-second blocks so 3+ hour WAVs stay < 100 MB RAM!
        let win_in_frames = in_sr * 30;
        let max_int = ((1i64 << (spec_in.bits_per_sample.saturating_sub(1))) as f32).max(1.0);

        let mut total_out_samples = 0usize;
        let mut cue_idx = 0usize;
        let mut skipped_song_windows = 0usize;
        let mut scene_ctx = String::new();
        let mut srt_lines: Vec<String> = Vec::new();
        let mut sample_cues: Vec<RustLongCueSummary> = Vec::new();
        let mut verify_buf: Vec<f32> = Vec::new();

        loop {
            let mut raw_mono = Vec::with_capacity(win_in_frames);
            match spec_in.sample_format {
                hound::SampleFormat::Int => {
                    let mut iter = reader.samples::<i32>();
                    for _ in 0..win_in_frames {
                        let mut acc = 0.0f32;
                        let mut got = 0usize;
                        for _ in 0..ch {
                            if let Some(Ok(v)) = iter.next() {
                                acc += (v as f32) / max_int;
                                got += 1;
                            }
                        }
                        if got == 0 {
                            break;
                        }
                        raw_mono.push(acc / (got as f32));
                    }
                }
                hound::SampleFormat::Float => {
                    let mut iter = reader.samples::<f32>();
                    for _ in 0..win_in_frames {
                        let mut acc = 0.0f32;
                        let mut got = 0usize;
                        for _ in 0..ch {
                            if let Some(Ok(v)) = iter.next() {
                                acc += v;
                                got += 1;
                            }
                        }
                        if got == 0 {
                            break;
                        }
                        raw_mono.push(acc / (got as f32));
                    }
                }
            }
            if raw_mono.is_empty() {
                break;
            }

            let orig_24k: Vec<f32> = if in_sr == out_sr {
                raw_mono
            } else {
                let n_out = ((raw_mono.len() as f64) * (out_sr as f64) / (in_sr as f64)).round() as usize;
                let mut res = vec![0.0f32; n_out.max(1)];
                for i in 0..res.len() {
                    let pos = (i as f64) * ((raw_mono.len() - 1) as f64) / ((res.len().max(2) - 1) as f64);
                    let i0 = (pos.floor() as usize).min(raw_mono.len() - 1);
                    let i1 = (i0 + 1).min(raw_mono.len() - 1);
                    let frac = (pos - (i0 as f64)) as f32;
                    res[i] = raw_mono[i0] * (1.0 - frac) + raw_mono[i1] * frac;
                }
                res
            };

            let win_offset_sec = (total_out_samples as f32) / (out_sr as f32);
            let cur_n = orig_24k.len();
            let (ja_clean, bgm_sfx) = self.vocal_denoiser.separate_chunk(&orig_24k, &self.dsp);

            let mut song_mask = vec![false; cur_n];
            if skip_songs {
                let mut ivs = self.dsp.detect_song_intervals(&orig_24k);
                ivs.extend(self.dsp.detect_song_intervals(&ja_clean));
                for (s_i, e_i) in ivs {
                    if e_i > s_i {
                        skipped_song_windows += 1;
                        for item in song_mask.iter_mut().take(e_i.min(cur_n)).skip(s_i) {
                            *item = true;
                        }
                    }
                }
            }

            // VAD dialogue island segmentation excluding detected song intervals!
            let hop = 240usize;
            let n_f = cur_n / hop;
            let mut active = vec![false; n_f];
            for f in 0..n_f {
                let is_song_f = song_mask[f * hop..(f + 1) * hop].iter().any(|&b| b);
                if is_song_f {
                    continue;
                }
                let sl = &ja_clean[f * hop..(f + 1) * hop];
                let r = (sl.iter().map(|v| v * v).sum::<f32>() / (hop as f32)).sqrt();
                active[f] = r > 0.012;
            }
            // Bridge <= 280ms intra-sentence gaps (never bridging across song frames!)
            let mut gap_s: Option<usize> = None;
            for f in 0..n_f {
                if !active[f] && gap_s.is_none() {
                    gap_s = Some(f);
                } else if active[f] {
                    if let Some(gs) = gap_s {
                        let crosses_song = (gs..f).any(|k| song_mask[k * hop]);
                        if f - gs <= 28 && !crosses_song {
                            for item in active.iter_mut().take(f).skip(gs) {
                                *item = true;
                            }
                        }
                    }
                    gap_s = None;
                }
            }

            let mut voc_buf = vec![0.0f32; cur_n];
            let mut dub_mask = vec![false; cur_n];

            let mut in_c = false;
            let mut c0 = 0usize;
            let mut islands: Vec<(usize, usize)> = Vec::new();
            for (f, &act) in active.iter().enumerate() {
                if act && !in_c {
                    in_c = true;
                    c0 = f;
                } else if (!act && in_c) || (in_c && (f - c0) >= 950) {
                    in_c = false;
                    let s_samp = c0.saturating_sub(5) * hop;
                    let e_samp = ((f + 5) * hop).min(cur_n);
                    if e_samp.saturating_sub(s_samp) >= out_sr * 3 / 4 {
                        islands.push((s_samp, e_samp));
                    }
                }
            }
            if in_c {
                let s_samp = c0.saturating_sub(5) * hop;
                if cur_n.saturating_sub(s_samp) >= out_sr * 3 / 4 {
                    islands.push((s_samp, cur_n));
                }
            }

            for (s_samp, e_samp) in islands {
                let res = self.dub_utterance_auto(
                    &ja_clean[s_samp..e_samp],
                    None,
                    None,
                    None,
                    &scene_ctx,
                    None,
                    signature_id,
                    ode_steps,
                    skip_songs,
                    false,
                );
                if res.skipped_as_song {
                    skipped_song_windows += 1;
                    for item in song_mask.iter_mut().take(e_samp).skip(s_samp) {
                        *item = true;
                    }
                    continue;
                }

                scene_ctx = res.hinglish_script.clone();
                let fit = (e_samp - s_samp).min(res.dubbed_wav.len());
                voc_buf[s_samp..s_samp + fit].copy_from_slice(&res.dubbed_wav[..fit]);
                for item in dub_mask.iter_mut().take(s_samp + fit).skip(s_samp) {
                    *item = true;
                }

                cue_idx += 1;
                let st_sec = win_offset_sec + (s_samp as f32) / (out_sr as f32);
                let en_sec = win_offset_sec + (e_samp as f32) / (out_sr as f32);
                srt_lines.push(format!(
                    "{}\n{} --> {}\n[{}] {}\n",
                    cue_idx,
                    format_srt_ts(st_sec),
                    format_srt_ts(en_sec),
                    res.character_id,
                    res.hinglish_script
                ));
                if sample_cues.len() < 8 {
                    sample_cues.push(RustLongCueSummary {
                        index: cue_idx,
                        start_sec: (st_sec * 100.0).round() / 100.0,
                        end_sec: (en_sec * 100.0).round() / 100.0,
                        character_id: res.character_id,
                        voice_recognized: res.voice_recognized,
                        speaker_f0_hz: res.speaker_f0_hz,
                        ja_transcript: res.ja_transcript,
                        hinglish_script: res.hinglish_script,
                    });
                }
            }

            for i in 0..cur_n {
                let mst = if song_mask[i] && !dub_mask[i] {
                    orig_24k[i]
                } else {
                    let duck = if dub_mask[i] { 0.68 } else { 1.0 };
                    (voc_buf[i] + bgm_sfx[i] * duck).clamp(-0.98, 0.98)
                };
                if dub_mask[i] && verify_buf.len() < out_sr * 6 {
                    verify_buf.push(mst);
                }
                let qv = (voc_buf[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
                let qm = (mst.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                w_voc.write_sample(qv).map_err(|e| e.to_string())?;
                w_mst.write_sample(qm).map_err(|e| e.to_string())?;
            }
            total_out_samples += cur_n;
        }

        w_voc.finalize().map_err(|e| e.to_string())?;
        w_mst.finalize().map_err(|e| e.to_string())?;
        fs::write(&srt_path, srt_lines.join("\n")).map_err(|e| e.to_string())?;

        let wm_ok = if verify_buf.len() >= out_sr {
            self.verify_watermark(&verify_buf).is_watermarked
        } else {
            false
        };

        let dur_sec = (total_out_samples as f32) / (out_sr as f32);
        let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let rtf = (elapsed_ms / 1000.0) / (dur_sec.max(1e-4) as f64);

        Ok(RustLongDubReport {
            output_master_wav: out_master_path.display().to_string(),
            output_vocals_wav: vocals_path.display().to_string(),
            srt_script_path: srt_path.display().to_string(),
            duration_sec: (dur_sec * 100.0).round() / 100.0,
            num_dubbed_cues: cue_idx,
            skipped_song_windows,
            elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
            real_time_factor: (rtf * 10000.0).round() / 10000.0,
            watermark_verified: wm_ok,
            sample_cues,
        })
    }

    pub fn verify_watermark(&self, wav: &[f32]) -> RustWatermarkReport {
        self.watermarker.detect(wav, self.dsp.sample_rate)
    }
}

fn format_srt_ts(sec: f32) -> String {
    let s = sec.max(0.0);
    let total_ms = (s * 1000.0).round() as u64;
    let h = total_ms / 3_600_000;
    let m = (total_ms % 3_600_000) / 60_000;
    let sc = (total_ms % 60_000) / 1_000;
    let ms = total_ms % 1_000;
    format!("{:02}:{:02}:{:02},{:03}", h, m, sc, ms)
}

/// Read mono 24kHz float32 WAV using `hound`.
pub fn read_wav_mono_f32(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| format!("Failed opening WAV {}: {}", path.display(), e))?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;

    let raw_samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let max_v = ((1i64 << (spec.bits_per_sample.saturating_sub(1))) as f32).max(1.0);
            reader
                .samples::<i32>()
                .map(|s| s.unwrap_or(0) as f32 / max_v)
                .collect()
        }
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap_or(0.0)).collect(),
    };

    let mono: Vec<f32> = if ch == 1 {
        raw_samples
    } else {
        raw_samples
            .chunks(ch)
            .map(|c| c.iter().sum::<f32>() / (c.len() as f32))
            .collect()
    };
    Ok((mono, spec.sample_rate))
}

/// Write mono 16-bit PCM WAV cleanly.
pub fn write_wav_pcm16(path: &Path, wav: &[f32], sample_rate: u32) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .map_err(|e| format!("Failed creating WAV {}: {}", path.display(), e))?;
    for &s in wav {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer.write_sample(q).map_err(|e| e.to_string())?;
    }
    writer.finalize().map_err(|e| e.to_string())
}
