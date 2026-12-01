//! Complete High-Efficiency Rust Dubbing & Watermark Engine (`RustCarbonEngine`).
//! Loads the exported Safetensors bundle from Python and executes end-to-end:
//!   Japanese WAV + Hinglish Script -> Voice Vault Recall -> Flap-Locked Prosody Planner ->
//!   4-Step OT-CFM Solver -> CarbonVocos 24kHz Vocoder -> Mandatory CarbonSign Watermark!

use crate::acoustic_vocoder::{
    RustCarbonVocos, RustOTCFMDecoder, RustProsodyPlanner, RustSpeakerEmotionEncoder,
};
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
struct SpeakerVaultJson {
    hidden_dim: usize,
    speaker_dim: usize,
    emotion_dim: usize,
    num_emotion_archetypes: usize,
    num_layers: usize,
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
    speaker_vault: SpeakerVaultJson,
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
    pub voice_similarity: f32,
    pub speaker_f0_hz: f32,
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

pub struct RustCarbonEngine {
    pub preset_name: String,
    pub default_ode_steps: usize,
    pub default_signature_id: u16,
    pub dsp: AudioDsp,
    pub tokenizer: HinglishRustTokenizer,
    pub voice_vault: RustVoiceVault,
    pub speaker_encoder: RustSpeakerEmotionEncoder,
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
        let voice_vault = RustVoiceVault::load(&bundle_dir.join("voice_vault"), cfg.speaker_vault.speaker_dim)?;

        let speaker_encoder = RustSpeakerEmotionEncoder::from_store(
            &ws,
            cfg.speaker_vault.hidden_dim,
            cfg.speaker_vault.emotion_dim,
            cfg.speaker_vault.num_layers,
            cfg.speaker_vault.num_emotion_archetypes,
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
            voice_vault,
            speaker_encoder,
            prosody_planner,
            acoustic_cfm,
            vocoder,
            watermarker,
        })
    }

    /// Synthesize studio-dubbed 24kHz Hinglish vocal (automatically watermarked with CarbonSign!)
    pub fn dub_utterance(
        &mut self,
        ja_ref_wav: &[f32],
        hinglish_script: &str,
        character_id_hint: Option<&str>,
        video_aperture_mel: Option<&[f32]>,
        signature_id: Option<u16>,
        ode_steps: Option<usize>,
    ) -> RustDubbingResult {
        self.dub_utterance_ext(
            ja_ref_wav,
            hinglish_script,
            character_id_hint,
            video_aperture_mel,
            signature_id,
            ode_steps,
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
        let t0 = Instant::now();
        let target_samples = ja_ref_wav.len();
        let (is_song, song_prob) = self.dsp.detect_song_prob(ja_ref_wav);
        if skip_if_song && is_song {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let dur_sec = (target_samples as f32) / (self.dsp.sample_rate as f32);
            return RustDubbingResult {
                preset_name: self.preset_name.clone(),
                skipped_as_song: true,
                song_probability: song_prob,
                character_id: "SONG_PASSTHROUGH".to_string(),
                voice_similarity: 1.0,
                speaker_f0_hz: 0.0,
                hinglish_script: "[SKIPPED_ANIME_SONG_OP_ED]".to_string(),
                syllable_count: 0,
                sample_rate: self.dsp.sample_rate,
                num_samples: target_samples,
                audio_duration_sec: (dur_sec * 1000.0).round() / 1000.0,
                elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
                real_time_factor: ((elapsed_ms / 1000.0) / (dur_sec.max(1e-4) as f64) * 10000.0).round() / 10000.0,
                watermark_snr_db: 0.0,
                signature_id: 0,
                dubbed_wav: ja_ref_wav.to_vec(),
            };
        }

        let (ja_mel, t_mel) = self.dsp.wav_to_mel(ja_ref_wav);

        // 1. Extract Japanese prosody & speaker baseline F0 first
        let (log_f0, voiced, log_energy, _) = self.dsp.extract_f0_and_energy(ja_ref_wav);
        let v_cnt: f32 = voiced.iter().sum::<f32>();
        let mean_log_f0: f32 = if v_cnt > 0.5 {
            log_f0.iter().zip(voiced.iter()).map(|(f, v)| f * v).sum::<f32>() / v_cnt
        } else {
            5.22
        };
        let detected_f0_hz = mean_log_f0.exp();

        // 2. Disentangled Speaker + Emotion Extraction & Persistent Voice Vault Recall
        let (raw_spk, e_emo) = self.speaker_encoder.forward(&ja_mel, t_mel);
        let (matched_char_id, canonical_spk, voice_sim, char_f0_hz) =
            self.voice_vault
                .match_or_remember(&raw_spk, character_id_hint, Some(detected_f0_hz));
        let spk_base_log_f0 = char_f0_hz.max(65.0).ln();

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

        // 3. Hinglish G2P + Schwa Deletion + Viseme Mapping
        let pv = self.tokenizer.text_to_phonemes(hinglish_script);

        // 4. Flap-Locked Duration & Speaker-F0-Anchored Prosody Planner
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

        // 5. 4-Step Optimal-Transport Flow Matching Acoustic Synthesis
        let steps = ode_steps.unwrap_or(self.default_ode_steps);
        let synth_mel = self.acoustic_cfm.synthesize(
            &acoustic_cond,
            &canonical_spk,
            &e_emo,
            t_mel,
            steps,
            0.667,
        );

        // 6. Speaker-Conditioned CarbonVocos NSF-Fourier Vocoder -> 24kHz Waveform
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

        // 7. MANDATORY CarbonSign Imperceptible Vocal Signature Embedding!
        let sig_id = signature_id.unwrap_or(self.default_signature_id) & 0xFFF;
        let (watermarked_wav, snr_db) = self.watermarker.embed(&clean_wav, sig_id, &self.dsp);

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let dur_sec = (target_samples as f32) / (self.dsp.sample_rate as f32);
        let rtf = (elapsed_ms / 1000.0) / (dur_sec.max(1e-4) as f64);

        RustDubbingResult {
            preset_name: self.preset_name.clone(),
            skipped_as_song: false,
            song_probability: song_prob,
            character_id: matched_char_id,
            voice_similarity: (voice_sim * 10000.0).round() / 10000.0,
            speaker_f0_hz: (char_f0_hz * 100.0).round() / 100.0,
            hinglish_script: hinglish_script.to_string(),
            syllable_count: pv.syllable_count,
            sample_rate: self.dsp.sample_rate,
            num_samples: watermarked_wav.len(),
            audio_duration_sec: (dur_sec * 1000.0).round() / 1000.0,
            elapsed_ms: (elapsed_ms * 100.0).round() / 1000.0,
            real_time_factor: (rtf * 10000.0).round() / 10000.0,
            watermark_snr_db: (snr_db * 100.0).round() / 100.0,
            signature_id: sig_id,
            dubbed_wav: watermarked_wav,
        }
    }

    pub fn verify_watermark(&self, wav: &[f32]) -> RustWatermarkReport {
        self.watermarker.detect(wav, self.dsp.sample_rate)
    }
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
