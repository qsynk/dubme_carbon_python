//! Native Rust Execution of CARBON-1 Speaker-Cloned Acoustic & NSF-Fourier Vocoder Pipeline:
//!   1. `RustSpeakerEmotionEncoder`: Extracts disentangled `e_spk` (with physical formant descriptor) & `e_emo`
//!   2. `RustProsodyPlanner`: Flap-locked duration alignment + Speaker-F0-Anchored pitch/energy transfer
//!   3. `RustOTCFMDecoder`: 4-step Optimal-Transport Flow Matching with Speaker Formant Prior Bias
//!   4. `RustCarbonVocos`: AdaLN-Zero Speaker-Conditioned NSF-Fourier Vocoder -> 24kHz studio audio!

use crate::dsp::AudioDsp;
use crate::nn::{
    gelu, silu, transpose_ct_to_tc, transpose_tc_to_ct, AdaLNConvNeXt1DBlock, Conv1d,
    ConvNeXt1DBlock, LayerNorm, Linear, RoPEMultiHeadAttention, WeightStore,
};
use crate::vault::l2_normalize;
use rustfft::num_complex::Complex32;
use std::f32::consts::PI;

pub struct AttentiveStatsPool {
    conv1: Conv1d,
    conv2: Conv1d,
    dim: usize,
}

impl AttentiveStatsPool {
    pub fn from_store(ws: &WeightStore, prefix: &str, dim: usize) -> Result<Self, String> {
        Ok(Self {
            conv1: Conv1d::from_store(ws, &format!("{}.attn.0", prefix), 0, 1, 1)?,
            conv2: Conv1d::from_store(ws, &format!("{}.attn.2", prefix), 0, 1, 1)?,
            dim,
        })
    }

    pub fn forward(&self, x_ct: &[f32], t_len: usize) -> Vec<f32> {
        let mut h = self.conv1.forward(x_ct, t_len);
        for v in &mut h {
            *v = v.tanh();
        }
        let scores = self.conv2.forward(&h, t_len);
        let mut out = vec![0.0f32; self.dim * 2];

        for c in 0..self.dim {
            let s_row = &scores[c * t_len..(c + 1) * t_len];
            let x_row = &x_ct[c * t_len..(c + 1) * t_len];
            let max_s = s_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut alpha = vec![0.0f32; t_len];
            let mut sum_a = 0.0f32;
            for t in 0..t_len {
                alpha[t] = (s_row[t] - max_s).exp();
                sum_a += alpha[t];
            }
            let inv = 1.0 / sum_a.max(1e-9);
            let mut mean = 0.0f32;
            for t in 0..t_len {
                alpha[t] *= inv;
                mean += alpha[t] * x_row[t];
            }
            let mut var = 0.0f32;
            for t in 0..t_len {
                let d = x_row[t] - mean;
                var += alpha[t] * d * d;
            }
            out[c] = mean;
            out[self.dim + c] = var.max(1e-6).sqrt();
        }
        out
    }
}

pub struct RustSpeakerEmotionEncoder {
    spk_in: Conv1d,
    spk_blocks: Vec<ConvNeXt1DBlock>,
    spk_pool: AttentiveStatsPool,
    spk_proj0: Linear,
    spk_proj2: Linear,
    spk_formant_skip: Linear,
    emo_in: Conv1d,
    emo_in_weight: Vec<f32>,
    emo_in_bias: Vec<f32>,
    emo_blocks: Vec<ConvNeXt1DBlock>,
    emo_frame_proj: Conv1d,
    emo_pool: AttentiveStatsPool,
    emo_query_proj: Linear,
    emo_classifier: Linear,
    archetype_bank: Vec<f32>,
    num_arch: usize,
    emo_dim: usize,
}

impl RustSpeakerEmotionEncoder {
    pub fn from_store(
        ws: &WeightStore,
        hidden_dim: usize,
        emo_dim: usize,
        num_layers: usize,
        num_arch: usize,
    ) -> Result<Self, String> {
        let mut spk_blocks = Vec::new();
        let mut emo_blocks = Vec::new();
        for i in 0..num_layers {
            let dil = 1usize << (i % 3);
            spk_blocks.push(ConvNeXt1DBlock::from_store(
                ws,
                &format!("speaker_encoder.spk_blocks.{}", i),
                5,
                dil,
            )?);
            emo_blocks.push(ConvNeXt1DBlock::from_store(
                ws,
                &format!("speaker_encoder.emo_blocks.{}", i),
                7,
                1,
            )?);
        }
        Ok(Self {
            spk_in: Conv1d::from_store(ws, "speaker_encoder.spk_in", 2, 1, 1)?,
            spk_blocks,
            spk_pool: AttentiveStatsPool::from_store(ws, "speaker_encoder.spk_pool", hidden_dim)?,
            spk_proj0: Linear::from_store(ws, "speaker_encoder.spk_proj.0")?,
            spk_proj2: Linear::from_store(ws, "speaker_encoder.spk_proj.2")?,
            spk_formant_skip: Linear::from_store(ws, "speaker_encoder.spk_formant_skip")?,
            emo_in: Conv1d::from_store(ws, "speaker_encoder.emo_in", 1, 1, 1)?,
            emo_in_weight: ws.get("speaker_encoder.emo_in_norm.weight")?.data.clone(),
            emo_in_bias: ws.get("speaker_encoder.emo_in_norm.bias")?.data.clone(),
            emo_blocks,
            emo_frame_proj: Conv1d::from_store(ws, "speaker_encoder.emo_frame_proj", 0, 1, 1)?,
            emo_pool: AttentiveStatsPool::from_store(ws, "speaker_encoder.emo_pool", emo_dim)?,
            emo_query_proj: Linear::from_store(ws, "speaker_encoder.emo_query_proj")?,
            emo_classifier: Linear::from_store(ws, "speaker_encoder.emo_classifier")?,
            archetype_bank: ws.get("speaker_encoder.archetype_bank")?.data.clone(),
            num_arch,
            emo_dim,
        })
    }

    pub fn forward(&self, mel: &[f32], t_len: usize) -> (Vec<f32>, Vec<f32>, usize) {
        let n_mels = mel.len() / t_len.max(1);
        let mut frame_en = vec![0.0f32; t_len];
        for t in 0..t_len {
            let mut s = 0.0f32;
            for m in 0..n_mels {
                s += mel[m * t_len + t];
            }
            frame_en[t] = s / (n_mels.max(1) as f32);
        }
        let thresh = (frame_en.iter().sum::<f32>() / (t_len.max(1) as f32)) - 0.5;
        let vw: Vec<f32> = frame_en
            .iter()
            .map(|&e| 1.0 / (1.0 + (-(e - thresh) * 2.0).exp()))
            .collect();
        let w_sum = vw.iter().sum::<f32>().max(1e-5);

        let mut mel_stats = vec![0.0f32; n_mels * 2];
        let mut ch_sum = 0.0f32;
        for m in 0..n_mels {
            let row = &mel[m * t_len..(m + 1) * t_len];
            let mean = row.iter().zip(vw.iter()).map(|(v, w)| v * w).sum::<f32>() / w_sum;
            let var = row
                .iter()
                .zip(vw.iter())
                .map(|(v, w)| (v - mean) * (v - mean) * w)
                .sum::<f32>()
                / w_sum;
            mel_stats[m] = mean;
            mel_stats[n_mels + m] = var.max(1e-5).sqrt();
            ch_sum += mean;
        }
        let ch_mean = ch_sum / (n_mels.max(1) as f32);
        for item in mel_stats.iter_mut().take(n_mels) {
            *item -= ch_mean;
        }
        let formant_vec = self.spk_formant_skip.forward_vec(&mel_stats);

        let mut hs = self.spk_in.forward(mel, t_len);
        for v in &mut hs {
            *v = gelu(*v);
        }
        for blk in &self.spk_blocks {
            hs = blk.forward(&hs, t_len);
        }
        let spk_stats = self.spk_pool.forward(&hs, t_len);
        let mut s1 = self.spk_proj0.forward_vec(&spk_stats);
        for v in &mut s1 {
            *v = silu(*v);
        }
        let mut s_raw = self.spk_proj2.forward_vec(&s1);
        for i in 0..s_raw.len() {
            s_raw[i] += formant_vec[i];
        }
        let e_spk = l2_normalize(&s_raw);

        // 2. Emotion Stream with InstanceNorm1d
        let mut he = self.emo_in.forward(mel, t_len);
        let h_dim = self.emo_in_weight.len();
        if t_len > 2 {
            for c in 0..h_dim {
                let row = &mut he[c * t_len..(c + 1) * t_len];
                let mean = row.iter().sum::<f32>() / (t_len as f32);
                let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (t_len as f32);
                let inv = 1.0 / (var + 1e-5).sqrt();
                for v in row.iter_mut() {
                    *v = (*v - mean) * inv * self.emo_in_weight[c] + self.emo_in_bias[c];
                }
            }
        }
        for v in &mut he {
            *v = gelu(*v);
        }
        for blk in &self.emo_blocks {
            he = blk.forward(&he, t_len);
        }
        let pf = self.emo_frame_proj.forward(&he, t_len);
        let emo_stats = self.emo_pool.forward(&pf, t_len);
        let emo_raw = self.emo_query_proj.forward_vec(&emo_stats);

        let scale = 1.0 / (self.emo_dim as f32).sqrt();
        let mut scores = vec![0.0f32; self.num_arch];
        let mut max_s = f32::NEG_INFINITY;
        for a in 0..self.num_arch {
            let bank_row = &self.archetype_bank[a * self.emo_dim..(a + 1) * self.emo_dim];
            let dot: f32 = emo_raw.iter().zip(bank_row.iter()).map(|(x, y)| x * y).sum();
            scores[a] = dot * scale;
            if scores[a] > max_s {
                max_s = scores[a];
            }
        }
        let mut sum_w = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_w += *s;
        }
        let mut combined = emo_raw.clone();
        for a in 0..self.num_arch {
            let w = scores[a] / sum_w.max(1e-9);
            let bank_row = &self.archetype_bank[a * self.emo_dim..(a + 1) * self.emo_dim];
            for d in 0..self.emo_dim {
                combined[d] += w * bank_row[d];
            }
        }
        let mean = combined.iter().sum::<f32>() / (self.emo_dim as f32);
        let var = combined.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (self.emo_dim as f32);
        let inv = 1.0 / (var + 1e-5).sqrt();
        let e_emo: Vec<f32> = combined.into_iter().map(|v| (v - mean) * inv).collect();

        let emo_logits = self.emo_classifier.forward_vec(&e_emo);
        let mut best_emo = 0usize;
        let mut best_ev = f32::NEG_INFINITY;
        for (i, &v) in emo_logits.iter().enumerate() {
            if v > best_ev {
                best_ev = v;
                best_emo = i;
            }
        }

        (e_spk, e_emo, best_emo)
    }
}

pub struct RustProsodyPlanner {
    phoneme_emb: Vec<f32>,
    viseme_emb: Vec<f32>,
    d_model: usize,
    cond_proj: Linear,
    attn_norm: LayerNorm,
    self_attn: RoPEMultiHeadAttention,
    text_convs: Vec<AdaLNConvNeXt1DBlock>,
    dur_conv0: Conv1d,
    dur_conv2: Conv1d,
    ja_prosody_proj: Conv1d,
    prosody_convs: Vec<AdaLNConvNeXt1DBlock>,
    prosody_out: Conv1d,
    acoustic_cond_proj: Conv1d,
}

impl RustProsodyPlanner {
    pub fn from_store(ws: &WeightStore, d_model: usize, conv_layers: usize, kernel_size: usize) -> Result<Self, String> {
        let mut text_convs = Vec::new();
        let mut prosody_convs = Vec::new();
        for i in 0..conv_layers {
            text_convs.push(AdaLNConvNeXt1DBlock::from_store(
                ws,
                &format!("prosody_planner.text_convs.{}", i),
                kernel_size,
                1,
            )?);
            prosody_convs.push(AdaLNConvNeXt1DBlock::from_store(
                ws,
                &format!("prosody_planner.prosody_convs.{}", i),
                5,
                1,
            )?);
        }
        Ok(Self {
            phoneme_emb: ws.get("prosody_planner.phoneme_emb.weight")?.data.clone(),
            viseme_emb: ws.get("prosody_planner.viseme_emb.weight")?.data.clone(),
            d_model,
            cond_proj: Linear::from_store(ws, "prosody_planner.cond_proj")?,
            attn_norm: LayerNorm::from_store(ws, "prosody_planner.attn_norm", 1e-5)?,
            self_attn: RoPEMultiHeadAttention::from_store(ws, "prosody_planner.self_attn", 4)?,
            text_convs,
            dur_conv0: Conv1d::from_store(ws, "prosody_planner.dur_head.0", 1, 1, 1)?,
            dur_conv2: Conv1d::from_store(ws, "prosody_planner.dur_head.2", 0, 1, 1)?,
            ja_prosody_proj: Conv1d::from_store(ws, "prosody_planner.ja_prosody_proj", 1, 1, 1)?,
            prosody_convs,
            prosody_out: Conv1d::from_store(ws, "prosody_planner.prosody_out", 0, 1, 1)?,
            acoustic_cond_proj: Conv1d::from_store(ws, "prosody_planner.acoustic_cond_proj", 0, 1, 1)?,
        })
    }

    pub fn forward(
        &self,
        phoneme_ids: &[usize],
        viseme_ids: &[usize],
        aperture_targets: &[f32],
        e_spk: &[f32],
        e_emo: &[f32],
        target_mel_len: usize,
        ja_prosody_3ch: &[f32],
        spk_base_log_f0: f32,
        video_aperture_mel: Option<&[f32]>,
    ) -> (Vec<f32>, Vec<f32>, Vec<usize>) {
        let l_len = phoneme_ids.len();
        let mut spk_emo = Vec::with_capacity(e_spk.len() + e_emo.len());
        spk_emo.extend_from_slice(e_spk);
        spk_emo.extend_from_slice(e_emo);
        let cond = self.cond_proj.forward_vec(&spk_emo);

        let mut x_tc = vec![0.0f32; l_len * self.d_model];
        for i in 0..l_len {
            let pid = phoneme_ids[i];
            let vid = viseme_ids[i];
            let p_row = &self.phoneme_emb[pid * self.d_model..(pid + 1) * self.d_model];
            let v_row = &self.viseme_emb[vid * self.d_model..(vid + 1) * self.d_model];
            for d in 0..self.d_model {
                x_tc[i * self.d_model + d] = p_row[d] + v_row[d];
            }
        }

        let x_norm = self.attn_norm.forward_seq(&x_tc, l_len);
        let attn_out = self.self_attn.forward_self(&x_norm, l_len);
        for i in 0..x_tc.len() {
            x_tc[i] += attn_out[i];
        }

        let mut h_ct = transpose_tc_to_ct(&x_tc, l_len, self.d_model);
        for blk in &self.text_convs {
            h_ct = blk.forward(&h_ct, &cond, l_len);
        }

        let mut d_h = self.dur_conv0.forward(&h_ct, l_len);
        for v in &mut d_h {
            *v = gelu(*v);
        }
        let log_dur = self.dur_conv2.forward(&d_h, l_len);
        let raw_w: Vec<f32> = log_dur
            .iter()
            .map(|&x| if x > 20.0 { x } else { (1.0 + x.exp()).ln() }.max(1e-4))
            .collect();

        let mut durations = vec![1usize; l_len];
        if target_mel_len > l_len && l_len > 0 {
            let rem = target_mel_len - l_len;
            let sum_w: f32 = raw_w.iter().sum::<f32>().max(1e-6);
            let mut fracs: Vec<(usize, f32)> = Vec::with_capacity(l_len);
            let mut allocated = l_len;
            for i in 0..l_len {
                let sc = raw_w[i] / sum_w * (rem as f32);
                let fl = sc.floor() as usize;
                durations[i] += fl;
                allocated += fl;
                fracs.push((i, sc - (fl as f32)));
            }
            fracs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for k in 0..target_mel_len.saturating_sub(allocated) {
                durations[fracs[k % l_len].0] += 1;
            }
        }

        let default_ap = vec![0.5f32; target_mel_len];
        let vid_ap = video_aperture_mel.unwrap_or(&default_ap);
        if video_aperture_mel.is_some() && l_len >= 2 {
            for _ in 0..2 {
                let mut cursor = 0usize;
                for i in 0..(l_len - 1) {
                    let di = durations[i];
                    let dnext = durations[i + 1];
                    let boundary = cursor + di;
                    let api = aperture_targets[i];
                    let apn = aperture_targets[i + 1];
                    let mut best_shift: isize = 0;
                    let mut best_cost = 0.0f32;
                    for shift in [-2isize, -1, 1, 2] {
                        if (di as isize) + shift < 1 || (dnext as isize) - shift < 1 {
                            continue;
                        }
                        let b_new = ((boundary as isize) + shift) as usize;
                        let lo = boundary.min(b_new);
                        let hi = boundary.max(b_new).min(vid_ap.len());
                        let mut old_e = 0.0f32;
                        let mut new_e = 0.0f32;
                        for f in lo..hi {
                            old_e += (vid_ap[f] - if shift > 0 { apn } else { api }).abs();
                            new_e += (vid_ap[f] - if shift > 0 { api } else { apn }).abs();
                        }
                        if new_e - old_e < best_cost - 1e-4 {
                            best_cost = new_e - old_e;
                            best_shift = shift;
                        }
                    }
                    if best_shift != 0 {
                        durations[i] = ((di as isize) + best_shift) as usize;
                        durations[i + 1] = ((dnext as isize) - best_shift) as usize;
                    }
                    cursor += durations[i];
                }
            }
        }

        let mut frame_feat = vec![0.0f32; self.d_model * target_mel_len];
        let mut aligned_ap = vec![0.0f32; target_mel_len];
        for c in 0..self.d_model {
            let mut t_cur = 0usize;
            for i in 0..l_len {
                let val = h_ct[c * l_len + i];
                for _ in 0..durations[i] {
                    if t_cur < target_mel_len {
                        frame_feat[c * target_mel_len + t_cur] = val;
                        if c == 0 {
                            aligned_ap[t_cur] = aperture_targets[i];
                        }
                        t_cur += 1;
                    }
                }
            }
        }

        let mut prosody_in = vec![0.0f32; 4 * target_mel_len];
        prosody_in[..3 * target_mel_len].copy_from_slice(ja_prosody_3ch);
        for t in 0..target_mel_len {
            prosody_in[3 * target_mel_len + t] = vid_ap[t.min(vid_ap.len().saturating_sub(1))];
        }
        let jp = self.ja_prosody_proj.forward(&prosody_in, target_mel_len);
        let mut ph = vec![0.0f32; self.d_model * target_mel_len];
        for i in 0..ph.len() {
            ph[i] = frame_feat[i] + jp[i];
        }
        for blk in &self.prosody_convs {
            ph = blk.forward(&ph, &cond, target_mel_len);
        }

        let p_raw = self.prosody_out.forward(&ph, target_mel_len);
        let mut pred_log_f0 = vec![0.0f32; target_mel_len];
        let mut pred_voiced_prob = vec![0.0f32; target_mel_len];
        let mut pred_log_energy = vec![0.0f32; target_mel_len];

        for t in 0..target_mel_len {
            let v_logit = p_raw[target_mel_len + t];
            let ph_vp = if aligned_ap[t] > 0.25 { 1.0 } else { 0.0 };
            let vp = 0.65 * (1.0 / (1.0 + (-v_logit).exp())) + 0.35 * ph_vp;
            pred_voiced_prob[t] = vp;
            let ja_df0 = ja_prosody_3ch[t].clamp(-0.65, 0.65);
            pred_log_f0[t] = if vp > 0.38 {
                spk_base_log_f0 + 0.50 * ja_df0 + 0.45 * p_raw[t].tanh()
            } else {
                0.0
            };
            pred_log_energy[t] = p_raw[2 * target_mel_len + t];
        }

        let mut ac_in = vec![0.0f32; (self.d_model + 3) * target_mel_len];
        ac_in[..self.d_model * target_mel_len].copy_from_slice(&ph);
        ac_in[self.d_model * target_mel_len..(self.d_model + 1) * target_mel_len].copy_from_slice(&pred_log_f0);
        ac_in[(self.d_model + 1) * target_mel_len..(self.d_model + 2) * target_mel_len]
            .copy_from_slice(&pred_voiced_prob);
        ac_in[(self.d_model + 2) * target_mel_len..(self.d_model + 3) * target_mel_len]
            .copy_from_slice(&pred_log_energy);

        let acoustic_cond = self.acoustic_cond_proj.forward(&ac_in, target_mel_len);
        (acoustic_cond, pred_log_f0, durations)
    }
}

pub struct RustOTCFMDecoder {
    prior_mel_head: Conv1d,
    spk_formant_bias: Linear,
    time_mlp0: Linear,
    time_mlp2: Linear,
    g_proj0: Linear,
    g_proj2: Linear,
    in_proj: Conv1d,
    down_blocks: Vec<AdaLNConvNeXt1DBlock>,
    mid_norm: LayerNorm,
    mid_attn: RoPEMultiHeadAttention,
    up_blocks: Vec<AdaLNConvNeXt1DBlock>,
    final_norm: LayerNorm,
    out_proj: Conv1d,
    mel_dim: usize,
    cond_dim: usize,
    hidden_dim: usize,
}

impl RustOTCFMDecoder {
    pub fn from_store(
        ws: &WeightStore,
        mel_dim: usize,
        cond_dim: usize,
        hidden_dim: usize,
        num_blocks: usize,
        n_heads: usize,
    ) -> Result<Self, String> {
        let mut down_blocks = Vec::new();
        for i in 0..(num_blocks / 2) {
            down_blocks.push(AdaLNConvNeXt1DBlock::from_store(
                ws,
                &format!("acoustic_cfm.estimator.down_blocks.{}", i),
                7,
                1usize << (i % 3),
            )?);
        }
        let mut up_blocks = Vec::new();
        for i in 0..(num_blocks - num_blocks / 2) {
            up_blocks.push(AdaLNConvNeXt1DBlock::from_store(
                ws,
                &format!("acoustic_cfm.estimator.up_blocks.{}", i),
                7,
                1usize << (i % 2),
            )?);
        }

        Ok(Self {
            prior_mel_head: Conv1d::from_store(ws, "acoustic_cfm.prior_mel_head", 0, 1, 1)?,
            spk_formant_bias: Linear::from_store(ws, "acoustic_cfm.spk_formant_bias")?,
            time_mlp0: Linear::from_store(ws, "acoustic_cfm.estimator.time_emb.mlp.0")?,
            time_mlp2: Linear::from_store(ws, "acoustic_cfm.estimator.time_emb.mlp.2")?,
            g_proj0: Linear::from_store(ws, "acoustic_cfm.estimator.global_cond_proj.0")?,
            g_proj2: Linear::from_store(ws, "acoustic_cfm.estimator.global_cond_proj.2")?,
            in_proj: Conv1d::from_store(ws, "acoustic_cfm.estimator.in_proj", 0, 1, 1)?,
            down_blocks,
            mid_norm: LayerNorm::from_store(ws, "acoustic_cfm.estimator.mid_norm", 1e-5)?,
            mid_attn: RoPEMultiHeadAttention::from_store(ws, "acoustic_cfm.estimator.mid_attn", n_heads)?,
            up_blocks,
            final_norm: LayerNorm::from_store(ws, "acoustic_cfm.estimator.final_norm", 1e-5)?,
            out_proj: Conv1d::from_store(ws, "acoustic_cfm.estimator.out_proj", 0, 1, 1)?,
            mel_dim,
            cond_dim,
            hidden_dim,
        })
    }

    fn time_embedding(&self, t_scalar: f32) -> Vec<f32> {
        let half = self.hidden_dim / 2;
        let mut raw = vec![0.0f32; self.hidden_dim];
        let denom = (half.saturating_sub(1)).max(1) as f32;
        for i in 0..half {
            let freq = (-10000.0f32.ln() * (i as f32) / denom).exp();
            let arg = t_scalar * freq * 1000.0;
            raw[i] = arg.sin();
            raw[half + i] = arg.cos();
        }
        let mut h = self.time_mlp0.forward_vec(&raw);
        for v in &mut h {
            *v = silu(*v);
        }
        self.time_mlp2.forward_vec(&h)
    }

    fn estimate_velocity(
        &self,
        x_t: &[f32],
        t_scalar: f32,
        mu_mel: &[f32],
        acoustic_cond: &[f32],
        e_spk: &[f32],
        e_emo: &[f32],
        t_len: usize,
    ) -> Vec<f32> {
        let t_vec = self.time_embedding(t_scalar);
        let mut g_in = Vec::with_capacity(t_vec.len() + e_spk.len() + e_emo.len());
        g_in.extend_from_slice(&t_vec);
        g_in.extend_from_slice(e_spk);
        g_in.extend_from_slice(e_emo);
        let mut gh = self.g_proj0.forward_vec(&g_in);
        for v in &mut gh {
            *v = silu(*v);
        }
        let g_cond = self.g_proj2.forward_vec(&gh);

        let in_ch = self.mel_dim * 2 + self.cond_dim;
        let mut cat = vec![0.0f32; in_ch * t_len];
        cat[..self.mel_dim * t_len].copy_from_slice(x_t);
        cat[self.mel_dim * t_len..2 * self.mel_dim * t_len].copy_from_slice(mu_mel);
        cat[2 * self.mel_dim * t_len..].copy_from_slice(acoustic_cond);

        let mut h = self.in_proj.forward(&cat, t_len);
        let mut skips = Vec::new();
        for blk in &self.down_blocks {
            h = blk.forward(&h, &g_cond, t_len);
            skips.push(h.clone());
        }

        let mut h_tc = transpose_ct_to_tc(&h, self.hidden_dim, t_len);
        let h_norm = self.mid_norm.forward_seq(&h_tc, t_len);
        let attn = self.mid_attn.forward_self(&h_norm, t_len);
        for i in 0..h_tc.len() {
            h_tc[i] += attn[i];
        }
        h = transpose_tc_to_ct(&h_tc, t_len, self.hidden_dim);

        for blk in &self.up_blocks {
            if let Some(sk) = skips.pop() {
                for i in 0..h.len() {
                    h[i] += 0.5 * sk[i];
                }
            }
            h = blk.forward(&h, &g_cond, t_len);
        }

        let h_tc = transpose_ct_to_tc(&h, self.hidden_dim, t_len);
        let h_fn = self.final_norm.forward_seq(&h_tc, t_len);
        let h_ct = transpose_tc_to_ct(&h_fn, t_len, self.hidden_dim);
        self.out_proj.forward(&h_ct, t_len)
    }

    pub fn synthesize(
        &self,
        acoustic_cond: &[f32],
        e_spk: &[f32],
        e_emo: &[f32],
        t_len: usize,
        ode_steps: usize,
        temperature: f32,
    ) -> Vec<f32> {
        let mut mu_mel = self.prior_mel_head.forward(acoustic_cond, t_len);
        let spk_bias = self.spk_formant_bias.forward_vec(e_spk);
        for m in 0..self.mel_dim {
            let b_val = spk_bias[m];
            for t in 0..t_len {
                mu_mel[m * t_len + t] += b_val;
            }
        }

        let mut state: u64 = 20261201;
        let mut next_u = || -> f32 {
            state = state.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            let u = ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64);
            (u.clamp(1e-7, 1.0 - 1e-7)) as f32
        };

        let mut x = vec![0.0f32; mu_mel.len()];
        for i in 0..x.len() {
            let u1 = next_u();
            let u2 = next_u();
            let g = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
            x[i] = mu_mel[i] + temperature * g;
        }

        if ode_steps == 0 {
            return mu_mel;
        }
        let dt = 1.0 / (ode_steps as f32);
        for s in 0..ode_steps {
            let t_cur = (s as f32) * dt;
            let v = self.estimate_velocity(&x, t_cur, &mu_mel, acoustic_cond, e_spk, e_emo, t_len);
            for i in 0..x.len() {
                x[i] += dt * v[i];
            }
        }
        x
    }
}

fn synthesize_nsf_glottal_source(log_f0: &[f32], target_samples: usize, sample_rate: usize) -> Vec<f32> {
    let t_frames = log_f0.len();
    if t_frames == 0 || target_samples == 0 {
        return vec![0.0; target_samples];
    }
    let voiced_f: Vec<f32> = log_f0.iter().map(|&v| if v > 1.0 { 1.0 } else { 0.0 }).collect();
    let f0_f: Vec<f32> = log_f0
        .iter()
        .zip(voiced_f.iter())
        .map(|(&lf, &vf)| lf.min(7.0).exp() * vf)
        .collect();

    let mut source = vec![0.0f32; target_samples];
    let mut inst_phase = 0.0f32;
    let sr = sample_rate as f32;

    for i in 0..target_samples {
        let pos = if target_samples > 1 {
            (i as f32) * ((t_frames - 1) as f32) / ((target_samples - 1) as f32)
        } else {
            0.0
        };
        let idx0 = (pos.floor() as usize).min(t_frames - 1);
        let idx1 = (idx0 + 1).min(t_frames - 1);
        let frac = pos - (idx0 as f32);

        let f0_i = f0_f[idx0] * (1.0 - frac) + f0_f[idx1] * frac;
        let v_i = voiced_f[idx0] * (1.0 - frac) + voiced_f[idx1] * frac;

        inst_phase += 2.0 * PI * f0_i / sr;
        if inst_phase > 2.0 * PI * 1024.0 {
            inst_phase -= 2.0 * PI * 1024.0;
        }

        if v_i > 1e-3 && f0_i > 40.0 {
            let mut s = 0.0f32;
            for k in 1..=10 {
                let kf = k as f32;
                if f0_i * kf < sr * 0.46 {
                    let amp = if k == 1 { 0.50 } else { 0.26 / kf };
                    s += amp * (kf * inst_phase).sin();
                }
            }
            source[i] = s * v_i;
        }
    }
    source
}

pub struct RustCarbonVocos {
    harm_proj: Option<Conv1d>,
    embed: Conv1d,
    norm_in: LayerNorm,
    backbone: Vec<AdaLNConvNeXt1DBlock>,
    norm_out: LayerNorm,
    head: Linear,
    nsf_gate: f32,
    hidden_dim: usize,
    n_freqs: usize,
}

impl RustCarbonVocos {
    pub fn from_store(
        ws: &WeightStore,
        hidden_dim: usize,
        num_layers: usize,
        n_fft: usize,
        use_harm: bool,
    ) -> Result<Self, String> {
        let mut backbone = Vec::new();
        for i in 0..num_layers {
            backbone.push(AdaLNConvNeXt1DBlock::from_store(
                ws,
                &format!("vocoder.backbone.{}", i),
                7,
                1,
            )?);
        }
        let harm_proj = if use_harm {
            Some(Conv1d::from_store(ws, "vocoder.harmonic_exc.proj", 1, 1, 1)?)
        } else {
            None
        };
        let nsf_gate = ws.get("vocoder.nsf_gate")?.data[0];
        Ok(Self {
            harm_proj,
            embed: Conv1d::from_store(ws, "vocoder.embed", 3, 1, 1)?,
            norm_in: LayerNorm::from_store(ws, "vocoder.norm_in", 1e-6)?,
            backbone,
            norm_out: LayerNorm::from_store(ws, "vocoder.norm_out", 1e-6)?,
            head: Linear::from_store(ws, "vocoder.head")?,
            nsf_gate,
            hidden_dim,
            n_freqs: n_fft / 2 + 1,
        })
    }

    pub fn synthesize(
        &self,
        mel: &[f32],
        log_f0: &[f32],
        e_spk: &[f32],
        t_len: usize,
        target_samples: usize,
        dsp: &AudioDsp,
    ) -> Vec<f32> {
        let x_in = if let Some(ref hp) = self.harm_proj {
            let num_h = 8usize;
            let mut raw = vec![0.0f32; (num_h * 2 + 1) * t_len];
            let mut cum_phase = 0.0f32;
            let sr = dsp.sample_rate as f32;
            let hop = dsp.hop_length as f32;
            for t in 0..t_len {
                let voiced = if log_f0[t] > 1.0 { 1.0 } else { 0.0 };
                let f0_hz = log_f0[t].min(7.0).exp() * voiced;
                cum_phase += 2.0 * PI * f0_hz * (hop / sr);
                for k in 1..=num_h {
                    let nyq = if f0_hz * (k as f32) < sr * 0.48 { 1.0 } else { 0.0 };
                    let ang = cum_phase * (k as f32);
                    raw[(k - 1) * t_len + t] = ang.sin() * voiced * nyq;
                    raw[(num_h + k - 1) * t_len + t] = ang.cos() * voiced * nyq;
                }
                raw[2 * num_h * t_len + t] = voiced;
            }
            let mut hexc = hp.forward(&raw, t_len);
            for v in &mut hexc {
                *v = silu(*v);
            }
            let mut cat = Vec::with_capacity(mel.len() + hexc.len());
            cat.extend_from_slice(mel);
            cat.extend_from_slice(&hexc);
            cat
        } else {
            mel.to_vec()
        };

        let x = self.embed.forward(&x_in, t_len);
        let x_tc = transpose_ct_to_tc(&x, self.hidden_dim, t_len);
        let x_ni = self.norm_in.forward_seq(&x_tc, t_len);
        let mut h = transpose_tc_to_ct(&x_ni, t_len, self.hidden_dim);
        for blk in &self.backbone {
            h = blk.forward(&h, e_spk, t_len);
        }
        let h_tc = transpose_ct_to_tc(&h, self.hidden_dim, t_len);
        let h_no = self.norm_out.forward_seq(&h_tc, t_len);
        let spec_tc = self.head.forward_seq(&h_no, t_len);

        let mut mag_env = vec![0.0f32; self.n_freqs * t_len];
        let mut neural_spec = vec![Complex32::new(0.0, 0.0); self.n_freqs * t_len];
        for t in 0..t_len {
            let row = &spec_tc[t * 2 * self.n_freqs..(t + 1) * 2 * self.n_freqs];
            for f in 0..self.n_freqs {
                let mag = row[f].clamp(-11.0, 5.0).exp();
                let ph = row[self.n_freqs + f];
                mag_env[f * t_len + t] = mag;
                neural_spec[f * t_len + t] = Complex32::new(mag * ph.cos(), mag * ph.sin());
            }
        }

        // Synthesize 24kHz NSF glottal harmonic source & filter by speaker vocal-tract envelope!
        let glottal_wav = synthesize_nsf_glottal_source(log_f0, target_samples, dsp.sample_rate);
        let (glottal_spec, tg_len) = dsp.stft(&glottal_wav);
        let common_t = t_len.min(tg_len);

        // Compute mel_basis^T @ exp(mel) vocal-tract filter [n_freqs, common_t]
        let mut mel_inv = vec![0.0f32; self.n_freqs * common_t];
        let mut max_per_t = vec![1e-5f32; common_t];
        let mut mean_mag_per_t = vec![1e-5f32; common_t];
        for m in 0..dsp.n_mels {
            let m_basis = &dsp.mel_basis[m * self.n_freqs..(m + 1) * self.n_freqs];
            for t in 0..common_t {
                let em = mel[m * t_len + t].min(9.2).exp();
                for f in 0..self.n_freqs {
                    let v = mel_inv[f * common_t + t] + m_basis[f] * em;
                    mel_inv[f * common_t + t] = v;
                }
            }
        }
        for t in 0..common_t {
            let mut sum_m = 0.0f32;
            for f in 0..self.n_freqs {
                let v = mel_inv[f * common_t + t];
                if v > max_per_t[t] {
                    max_per_t[t] = v;
                }
                sum_m += mag_env[f * t_len + t];
            }
            mean_mag_per_t[t] = (sum_m / (self.n_freqs as f32)).max(1e-5);
        }

        let mix_w = 1.0 / (1.0 + (-self.nsf_gate).exp());
        let mut combined_spec = vec![Complex32::new(0.0, 0.0); self.n_freqs * common_t];
        for t in 0..common_t {
            let is_voiced = log_f0[t] > 1.0;
            for f in 0..self.n_freqs {
                let mf = (mel_inv[f * common_t + t] / max_per_t[t]).clamp(0.20, 1.44).sqrt();
                let mn = (mag_env[f * t_len + t] / mean_mag_per_t[t]).clamp(0.35, 2.20);
                let fg = glottal_spec[f * tg_len + t] * (mf * (0.65 + 0.35 * mn));
                let ns = neural_spec[f * t_len + t];
                combined_spec[f * common_t + t] = if is_voiced {
                    fg * mix_w + ns * ((1.0 - mix_w) * 0.20)
                } else {
                    ns
                };
            }
        }

        let mut wav = dsp.istft(&combined_spec, common_t, Some(target_samples));
        for v in &mut wav {
            *v = v.tanh();
        }
        wav
    }
}
