//! High-speed 24kHz STFT, Overlap-Add iSTFT, Log-Mel, F0, and Bark Psychoacoustic Masking in pure Rust.
//! Matches `dubme_carbon/dsp/audio_mel.py` (`center=True`, reflect padding, periodic Hann window) 1:1!

use rustfft::{num_complex::Complex32, FftPlanner};
use std::f32::consts::PI;

#[derive(Clone, Debug)]
pub struct AudioDsp {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub n_freqs: usize,
    pub window: Vec<f32>,
    pub mel_basis: Vec<f32>, // [n_mels * n_freqs]
}

impl AudioDsp {
    pub fn new(sample_rate: usize, n_fft: usize, hop_length: usize, n_mels: usize, mel_basis: Vec<f32>) -> Self {
        let n_freqs = n_fft / 2 + 1;
        // Periodic Hann window matching torch.hann_window(n_fft, periodic=True)
        let window: Vec<f32> = (0..n_fft)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f32) / (n_fft as f32)).cos())
            .collect();
        Self {
            sample_rate,
            n_fft,
            hop_length,
            n_mels,
            n_freqs,
            window,
            mel_basis,
        }
    }

    fn reflect_pad(wav: &[f32], pad: usize) -> Vec<f32> {
        let n = wav.len();
        if n == 0 {
            return vec![0.0; 2 * pad];
        }
        let mut out = Vec::with_capacity(n + 2 * pad);
        for i in (1..=pad).rev() {
            let idx = if n > 1 { i.min(n - 1) } else { 0 };
            out.push(wav[idx]);
        }
        out.extend_from_slice(wav);
        for i in 1..=pad {
            let idx = if n > 1 { n - 1 - i.min(n - 1) } else { 0 };
            out.push(wav[idx]);
        }
        out
    }

    /// Compute complex STFT with shape [n_freqs, num_frames] stored row-major: spec[f * T + t].
    pub fn stft(&self, wav: &[f32]) -> (Vec<Complex32>, usize) {
        let pad = self.n_fft / 2;
        let padded = Self::reflect_pad(wav, pad);
        let num_frames = if padded.len() >= self.n_fft {
            (padded.len() - self.n_fft) / self.hop_length + 1
        } else {
            1
        };

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(self.n_fft);
        let mut buf = vec![Complex32::new(0.0, 0.0); self.n_fft];
        let mut spec = vec![Complex32::new(0.0, 0.0); self.n_freqs * num_frames];

        for t in 0..num_frames {
            let start = t * self.hop_length;
            for i in 0..self.n_fft {
                let sample = if start + i < padded.len() { padded[start + i] } else { 0.0 };
                buf[i] = Complex32::new(sample * self.window[i], 0.0);
            }
            fft.process(&mut buf);
            for f in 0..self.n_freqs {
                spec[f * num_frames + t] = buf[f];
            }
        }
        (spec, num_frames)
    }

    /// Reconstruct time-domain waveform from [n_freqs, T] complex STFT via NOLA-exact Overlap-Add iSTFT.
    pub fn istft(&self, spec: &[Complex32], num_frames: usize, target_length: Option<usize>) -> Vec<f32> {
        let padded_len = (num_frames.saturating_sub(1)) * self.hop_length + self.n_fft;
        let mut out_acc = vec![0.0f32; padded_len];
        let mut win_sq_acc = vec![0.0f32; padded_len];

        let mut planner = FftPlanner::<f32>::new();
        let ifft = planner.plan_fft_inverse(self.n_fft);
        let mut buf = vec![Complex32::new(0.0, 0.0); self.n_fft];
        let inv_n = 1.0 / (self.n_fft as f32);

        for t in 0..num_frames {
            for f in 0..self.n_freqs {
                buf[f] = spec[f * num_frames + t];
            }
            // Conjugate Hermitian symmetry for real inverse FFT
            for f in 1..(self.n_fft - self.n_freqs + 1) {
                buf[self.n_fft - f] = buf[f].conj();
            }
            ifft.process(&mut buf);
            let start = t * self.hop_length;
            for i in 0..self.n_fft {
                let w = self.window[i];
                out_acc[start + i] += buf[i].re * inv_n * w;
                win_sq_acc[start + i] += w * w;
            }
        }

        for i in 0..padded_len {
            if win_sq_acc[i] > 1e-8 {
                out_acc[i] /= win_sq_acc[i];
            }
        }

        let pad = self.n_fft / 2;
        let unpadded_end = padded_len.saturating_sub(pad);
        let mut wav = if unpadded_end > pad {
            out_acc[pad..unpadded_end].to_vec()
        } else {
            Vec::new()
        };

        if let Some(len) = target_length {
            wav.resize(len, 0.0);
        }
        wav
    }

    /// Compute 80-band Log-Mel Spectrogram [n_mels, T] row-major.
    pub fn wav_to_mel(&self, wav: &[f32]) -> (Vec<f32>, usize) {
        let (spec, t_frames) = self.stft(wav);
        let mut mag = vec![0.0f32; self.n_freqs * t_frames];
        for i in 0..spec.len() {
            mag[i] = (spec[i].norm_sqr() + 1e-9).sqrt();
        }

        let mut log_mel = vec![0.0f32; self.n_mels * t_frames];
        for m in 0..self.n_mels {
            let m_row = &self.mel_basis[m * self.n_freqs..(m + 1) * self.n_freqs];
            for t in 0..t_frames {
                let mut sum = 0.0f32;
                for f in 0..self.n_freqs {
                    sum += m_row[f] * mag[f * t_frames + t];
                }
                log_mel[m * t_frames + t] = sum.max(1e-5).ln();
            }
        }
        (log_mel, t_frames)
    }

    /// Fast Wiener-Khinchin autocorrelation F0, voiced flag, and log-energy per frame.
    pub fn extract_f0_and_energy(&self, wav: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>, usize) {
        let (spec, t_frames) = self.stft(wav);
        let mut log_f0 = vec![0.0f32; t_frames];
        let mut voiced = vec![0.0f32; t_frames];
        let mut log_energy = vec![0.0f32; t_frames];

        let mut planner = FftPlanner::<f32>::new();
        let ifft = planner.plan_fft_inverse(self.n_fft);
        let mut p_buf = vec![Complex32::new(0.0, 0.0); self.n_fft];

        let lag_min = (self.sample_rate as f32 / 950.0).floor().max(1.0) as usize;
        let lag_max = ((self.sample_rate as f32 / 65.0).floor() as usize).min(self.n_fft / 2 - 1);

        for t in 0..t_frames {
            let mut mean_sq = 0.0f32;
            for f in 0..self.n_freqs {
                let p = spec[f * t_frames + t].norm_sqr();
                mean_sq += p;
                p_buf[f] = Complex32::new(p, 0.0);
            }
            for f in 1..(self.n_fft - self.n_freqs + 1) {
                p_buf[self.n_fft - f] = p_buf[f];
            }
            let energy = (mean_sq / (self.n_freqs as f32) + 1e-8).sqrt();
            log_energy[t] = energy.max(1e-5).ln();

            ifft.process(&mut p_buf);
            let acf0 = (p_buf[0].re / (self.n_fft as f32)).max(1e-8);
            let mut crossed_zero = false;
            for lag in 1..lag_min {
                if p_buf[lag].re <= 0.0 {
                    crossed_zero = true;
                    break;
                }
            }
            let mut best_val = -1.0f32;
            let mut best_lag = lag_min;
            for lag in lag_min..=lag_max {
                let raw_r = p_buf[lag].re / (self.n_fft as f32);
                if raw_r <= 0.0 {
                    crossed_zero = true;
                }
                if !crossed_zero {
                    continue;
                }
                let v = raw_r / acf0;
                if v > best_val {
                    best_val = v;
                    best_lag = lag;
                }
            }
            if best_val > 0.30 && energy > 0.012 {
                voiced[t] = 1.0;
                let f0_hz = (self.sample_rate as f32) / (best_lag as f32);
                log_f0[t] = f0_hz.max(65.0).ln();
            }
        }
        (log_f0, voiced, log_energy, t_frames)
    }

    /// Detect whether an audio clip is predominantly an anime song (OP/ED/insert singing) vs spoken dialogue.
    pub fn detect_song_prob(&self, wav: &[f32]) -> (bool, f32) {
        if wav.len() < self.n_fft * 4 {
            return (false, 0.0);
        }
        let (lf0, voiced, log_energy, t_frames) = self.extract_f0_and_energy(wav);
        if t_frames < 25 {
            return (false, 0.0);
        }
        let lin_env: Vec<f32> = log_energy.iter().map(|&e| e.exp()).collect();

        let lag = 20usize;
        let mut steady = vec![0.0f32; t_frames];
        for t in lag..t_frames {
            let v_avg = voiced[t - lag..=t].iter().sum::<f32>() / ((lag + 1) as f32);
            if v_avg > 0.90 && (lf0[t] - lf0[t - lag]).abs() < 0.025 {
                steady[t] = 1.0;
            }
        }
        let early_mean = steady[lag..(2 * lag).min(t_frames)].iter().sum::<f32>()
            / (((2 * lag).min(t_frames) - lag).max(1) as f32);
        for t in 0..lag {
            steady[t] = early_mean;
        }

        let win = 161usize.min(t_frames);
        let half = win / 2;
        let mut sum_p = 0.0f32;
        let mut cnt_v = 0usize;
        let mut song_frames = 0usize;

        for t in 0..t_frames {
            let lo = t.saturating_sub(half);
            let hi = (t + half).min(t_frames - 1);
            let span = (hi - lo + 1) as f32;
            let vd = voiced[lo..=hi].iter().sum::<f32>() / span;
            let nh = ((steady[lo..=hi].iter().sum::<f32>() / span) / vd.max(0.20)).clamp(0.0, 1.0);

            let e_mean = lin_env[lo..=hi].iter().sum::<f32>() / span;
            let e_var = lin_env[lo..=hi]
                .iter()
                .map(|&v| (v - e_mean) * (v - e_mean))
                .sum::<f32>()
                / span;
            let env_cv = e_var.max(1e-8).sqrt() / (e_mean + 1e-5);

            let raw = 3.5 * (vd - 0.80) + 4.5 * (nh - 0.55) + 2.8 * (0.32 - env_cv);
            let p = if vd > 0.50 {
                1.0 / (1.0 + (-raw).exp())
            } else {
                0.0
            };
            if p >= 0.56 {
                song_frames += 1;
            }
            if voiced[t] > 0.5 {
                sum_p += p;
                cnt_v += 1;
            }
        }

        let mean_p = if cnt_v > 0 { sum_p / (cnt_v as f32) } else { 0.0 };
        let is_song = (song_frames * 2 >= t_frames && t_frames >= 180) || (mean_p >= 0.56 && t_frames >= 180);
        (is_song, (mean_p * 10000.0).round() / 10000.0)
    }

    /// Extract sample intervals `(start_sample, end_sample)` of OP/ED/insert songs (>= 1.8s) inside a long window!
    pub fn detect_song_intervals(&self, wav: &[f32]) -> Vec<(usize, usize)> {
        if wav.len() < self.n_fft * 4 {
            return Vec::new();
        }
        let (lf0, voiced, log_energy, t_frames) = self.extract_f0_and_energy(wav);
        if t_frames < 180 {
            return Vec::new();
        }
        let lin_env: Vec<f32> = log_energy.iter().map(|&e| e.exp()).collect();
        let lag = 20usize;
        let mut steady = vec![0.0f32; t_frames];
        for t in lag..t_frames {
            let v_avg = voiced[t - lag..=t].iter().sum::<f32>() / ((lag + 1) as f32);
            if v_avg > 0.90 && (lf0[t] - lf0[t - lag]).abs() < 0.025 {
                steady[t] = 1.0;
            }
        }
        let early_mean = steady[lag..(2 * lag).min(t_frames)].iter().sum::<f32>()
            / (((2 * lag).min(t_frames) - lag).max(1) as f32);
        for item in steady.iter_mut().take(lag) {
            *item = early_mean;
        }

        let win = 161usize.min(t_frames);
        let half = win / 2;
        let mut intervals = Vec::new();
        let mut in_song = false;
        let mut s0 = 0usize;

        for t in 0..t_frames {
            let lo = t.saturating_sub(half);
            let hi = (t + half).min(t_frames - 1);
            let span = (hi - lo + 1) as f32;
            let vd = voiced[lo..=hi].iter().sum::<f32>() / span;
            let nh = ((steady[lo..=hi].iter().sum::<f32>() / span) / vd.max(0.20)).clamp(0.0, 1.0);
            let e_mean = lin_env[lo..=hi].iter().sum::<f32>() / span;
            let e_var = lin_env[lo..=hi]
                .iter()
                .map(|&v| (v - e_mean) * (v - e_mean))
                .sum::<f32>()
                / span;
            let env_cv = e_var.max(1e-8).sqrt() / (e_mean + 1e-5);
            let raw = 3.5 * (vd - 0.80) + 4.5 * (nh - 0.55) + 2.8 * (0.32 - env_cv);
            let p = if vd > 0.50 {
                1.0 / (1.0 + (-raw).exp())
            } else {
                0.0
            };

            if p >= 0.56 && !in_song {
                in_song = true;
                s0 = t;
            } else if p < 0.56 && in_song {
                in_song = false;
                if t - s0 >= 180 {
                    intervals.push(((s0 * self.hop_length).min(wav.len()), (t * self.hop_length).min(wav.len())));
                }
            }
        }
        if in_song && t_frames - s0 >= 180 {
            intervals.push(((s0 * self.hop_length).min(wav.len()), wav.len()));
        }
        intervals
    }
}

/// Psychoacoustic simultaneous masking threshold M[f, t] matching Python `compute_bark_masking_threshold`!
pub fn compute_bark_masking_threshold(mag: &[f32], n_freqs: usize, t_frames: usize) -> Vec<f32> {
    let mut mask = vec![0.0f32; n_freqs * t_frames];
    for t in 0..t_frames {
        let mut mean_sq = 0.0f32;
        for f in 0..n_freqs {
            let v = mag[f * t_frames + t];
            mean_sq += v * v;
        }
        let rms = (mean_sq / (n_freqs as f32) + 1e-10).sqrt();
        let vad_gate = 1.0 / (1.0 + (-(rms - 0.015) * 120.0).exp());

        // 9-bin avg_pool1d with padding=4 (count_include_pad=True default in PyTorch avg_pool1d!)
        for f in 0..n_freqs {
            let mut sum = 0.0f32;
            let lo = f.saturating_sub(4);
            let hi = (f + 4).min(n_freqs - 1);
            for k in lo..=hi {
                sum += mag[k * t_frames + t];
            }
            let spread = sum / 9.0;
            mask[f * t_frames + t] = 0.08 * spread * vad_gate;
        }
    }
    mask
}
