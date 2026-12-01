//! `dubme-carbon-rs`: High-Efficiency Unified Omni-Dubbing & CarbonSign Engine in Pure Rust.

pub mod acoustic_vocoder;
pub mod asr_script;
pub mod denoiser;
pub mod dsp;
pub mod nn;
pub mod pipeline;
pub mod tokenizer;
pub mod vault;
pub mod watermark;

pub use pipeline::{
    read_wav_mono_f32, write_wav_pcm16, RustCarbonEngine, RustDubbingResult, RustLongDubReport,
};
pub use watermark::RustWatermarkReport;

#[cfg(test)]
mod tests {
    use super::dsp::AudioDsp;
    use super::watermark::{compute_crc8, pack_signature_bits};
    use std::f32::consts::PI;

    #[test]
    fn test_rust_stft_istft_exact_roundtrip() {
        let dsp = AudioDsp::new(24000, 960, 240, 80, vec![0.0; 80 * 481]);
        let wav: Vec<f32> = (0..12000)
            .map(|i| {
                let t = (i as f32) / 24000.0;
                0.45 * (2.0 * PI * 220.0 * t).sin() + 0.2 * (2.0 * PI * 440.0 * t).sin()
            })
            .collect();
        let (spec, t_frames) = dsp.stft(&wav);
        let recon = dsp.istft(&spec, t_frames, Some(wav.len()));
        let max_err = wav
            .iter()
            .zip(recon.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "STFT/iSTFT max error too large: {}", max_err);
    }

    #[test]
    fn test_crc8_ring_packing_matches_spec() {
        let bits = pack_signature_bits(&[1, 1, 1, 0, 0, 1, 0, 1], 0xCB, 1, 0x5E9);
        assert_eq!(bits.len(), 40);
        let calc = compute_crc8(&bits[8..32]);
        assert_eq!(&bits[32..40], &calc[..]);
    }
}
