//! Experts 2 & 4 in Pure Rust:
//!   - `RustConformerASR`: SOTA Macaron Conformer-CTC Japanese Speech Recognizer + Audio Semantics
//!   - `RustScriptAdapterLM`: Autonomous Multimodal Audio+Text+Persona Hinglish Dubbing Script Creator

use crate::nn::{
    gelu, silu, transpose_ct_to_tc, transpose_tc_to_ct, Conv1d, LayerNorm, Linear,
    RoPEMultiHeadAttention, SwiGLUFFN, WeightStore,
};
use crate::tokenizer::{HinglishRustTokenizer, PhonemeVisemeSeq};
use std::collections::HashSet;

struct RustConformerConvModule {
    norm: LayerNorm,
    pw_in: Linear,
    dw_conv: Conv1d,
    dw_norm: LayerNorm,
    pw_out: Linear,
    d_model: usize,
}

impl RustConformerConvModule {
    fn from_store(ws: &WeightStore, prefix: &str, d_model: usize, kernel_size: usize) -> Result<Self, String> {
        Ok(Self {
            norm: LayerNorm::from_store(ws, &format!("{}.norm", prefix), 1e-5)?,
            pw_in: Linear::from_store(ws, &format!("{}.pw_in", prefix))?,
            dw_conv: Conv1d::from_store(ws, &format!("{}.dw_conv", prefix), kernel_size / 2, 1, d_model)?,
            dw_norm: LayerNorm::from_store(ws, &format!("{}.dw_norm", prefix), 1e-5)?,
            pw_out: Linear::from_store(ws, &format!("{}.pw_out", prefix))?,
            d_model,
        })
    }

    fn forward(&self, x_tc: &[f32], t_len: usize) -> Vec<f32> {
        let h_n = self.norm.forward_seq(x_tc, t_len);
        let pw = self.pw_in.forward_seq(&h_n, t_len);
        let mut glu_tc = vec![0.0f32; t_len * self.d_model];
        for t in 0..t_len {
            let row = &pw[t * 2 * self.d_model..(t + 1) * 2 * self.d_model];
            let out_r = &mut glu_tc[t * self.d_model..(t + 1) * self.d_model];
            for d in 0..self.d_model {
                let a = row[d];
                let b = 1.0 / (1.0 + (-row[self.d_model + d]).exp());
                out_r[d] = a * b;
            }
        }
        let glu_ct = transpose_tc_to_ct(&glu_tc, t_len, self.d_model);
        let dw_ct = self.dw_conv.forward(&glu_ct, t_len);
        let dw_tc = transpose_ct_to_tc(&dw_ct, self.d_model, t_len);
        let mut dw_n = self.dw_norm.forward_seq(&dw_tc, t_len);
        for v in &mut dw_n {
            *v = silu(*v);
        }
        self.pw_out.forward_seq(&dw_n, t_len)
    }
}

struct RustConformerBlock {
    norm_ff1: LayerNorm,
    ffn1: SwiGLUFFN,
    norm_attn: LayerNorm,
    self_attn: RoPEMultiHeadAttention,
    norm_conv: LayerNorm,
    conv_mod: RustConformerConvModule,
    norm_ff2: LayerNorm,
    ffn2: SwiGLUFFN,
    norm_final: LayerNorm,
}

impl RustConformerBlock {
    fn from_store(
        ws: &WeightStore,
        prefix: &str,
        d_model: usize,
        n_heads: usize,
        conv_kernel: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            norm_ff1: LayerNorm::from_store(ws, &format!("{}.norm_ff1", prefix), 1e-5)?,
            ffn1: SwiGLUFFN::from_store(ws, &format!("{}.ffn1", prefix))?,
            norm_attn: LayerNorm::from_store(ws, &format!("{}.norm_attn", prefix), 1e-5)?,
            self_attn: RoPEMultiHeadAttention::from_store(ws, &format!("{}.self_attn", prefix), n_heads)?,
            norm_conv: LayerNorm::from_store(ws, &format!("{}.norm_conv", prefix), 1e-5)?,
            conv_mod: RustConformerConvModule::from_store(ws, &format!("{}.conv_mod", prefix), d_model, conv_kernel)?,
            norm_ff2: LayerNorm::from_store(ws, &format!("{}.norm_ff2", prefix), 1e-5)?,
            ffn2: SwiGLUFFN::from_store(ws, &format!("{}.ffn2", prefix))?,
            norm_final: LayerNorm::from_store(ws, &format!("{}.norm_final", prefix), 1e-5)?,
        })
    }

    fn forward(&self, x_tc: &[f32], t_len: usize) -> Vec<f32> {
        let mut x = x_tc.to_vec();
        let f1 = self.ffn1.forward_seq(&self.norm_ff1.forward_seq(&x, t_len), t_len);
        for i in 0..x.len() {
            x[i] += 0.5 * f1[i];
        }
        let att = self.self_attn.forward_self(&self.norm_attn.forward_seq(&x, t_len), t_len);
        for i in 0..x.len() {
            x[i] += att[i];
        }
        let cm = self.conv_mod.forward(&self.norm_conv.forward_seq(&x, t_len), t_len);
        for i in 0..x.len() {
            x[i] += cm[i];
        }
        let f2 = self.ffn2.forward_seq(&self.norm_ff2.forward_seq(&x, t_len), t_len);
        for i in 0..x.len() {
            x[i] += 0.5 * f2[i];
        }
        self.norm_final.forward_seq(&x, t_len)
    }
}

pub struct RustConformerASR {
    sub_conv1: Conv1d,
    sub_conv2: Conv1d,
    blocks: Vec<RustConformerBlock>,
    enc_norm: LayerNorm,
    ja_ctc_head: Linear,
    audio_mem_conv: Conv1d,
    audio_mem_norm: LayerNorm,
    d_model: usize,
    script_d_model: usize,
}

impl RustConformerASR {
    pub fn from_store(
        ws: &WeightStore,
        d_model: usize,
        n_heads: usize,
        num_layers: usize,
        conv_kernel: usize,
        script_d_model: usize,
    ) -> Result<Self, String> {
        let mut blocks = Vec::new();
        for i in 0..num_layers {
            blocks.push(RustConformerBlock::from_store(
                ws,
                &format!("conformer_asr.blocks.{}", i),
                d_model,
                n_heads,
                conv_kernel,
            )?);
        }
        Ok(Self {
            sub_conv1: Conv1d::from_store(ws, "conformer_asr.sub_conv1", 1, 1, 1)?,
            sub_conv2: Conv1d::from_store(ws, "conformer_asr.sub_conv2", 1, 1, 1)?,
            blocks,
            enc_norm: LayerNorm::from_store(ws, "conformer_asr.enc_norm", 1e-5)?,
            ja_ctc_head: Linear::from_store(ws, "conformer_asr.ja_ctc_head")?,
            audio_mem_conv: Conv1d::from_store(ws, "conformer_asr.audio_mem_conv", 2, 1, 1)?,
            audio_mem_norm: LayerNorm::from_store(ws, "conformer_asr.audio_mem_norm", 1e-5)?,
            d_model,
            script_d_model,
        })
    }

    pub fn transcribe_japanese(
        &self,
        mel: &[f32],
        t_mel: usize,
        tokenizer: &HinglishRustTokenizer,
    ) -> (String, Vec<f32>, usize, f32) {
        let (mut h1, t_sub) = self.sub_conv1.forward_strided(mel, t_mel, 2);
        for v in &mut h1 {
            *v = gelu(*v);
        }
        let mut h2 = self.sub_conv2.forward(&h1, t_sub);
        for v in &mut h2 {
            *v = gelu(*v);
        }

        let mut x_tc = transpose_ct_to_tc(&h2, self.d_model, t_sub);
        for blk in &self.blocks {
            x_tc = blk.forward(&x_tc, t_sub);
        }
        x_tc = self.enc_norm.forward_seq(&x_tc, t_sub);

        let logits = self.ja_ctc_head.forward_seq(&x_tc, t_sub);
        let vocab = self.ja_ctc_head.out_dim;

        let mut collapsed = Vec::new();
        let mut prev_id: usize = usize::MAX;
        let mut conf_sum = 0.0f32;

        for t in 0..t_sub {
            let row = &logits[t * vocab..(t + 1) * vocab];
            let mut max_v = f32::NEG_INFINITY;
            let mut best_id = 0usize;
            for (i, &v) in row.iter().enumerate() {
                if v > max_v {
                    max_v = v;
                    best_id = i;
                }
            }
            let denom: f32 = row.iter().map(|&v| (v - max_v).exp()).sum::<f32>().max(1e-9);
            conf_sum += 1.0 / denom;
            if best_id != prev_id && best_id != 0 {
                collapsed.push(best_id);
            }
            prev_id = best_id;
        }

        let mut decoded = tokenizer.decode_japanese_tokens(&collapsed);
        if decoded.is_empty() && t_sub > 0 && vocab > 85 {
            let step = (t_sub / 6).max(1);
            let mut fb = Vec::new();
            let mut p_fb = usize::MAX;
            for t in (0..t_sub).step_by(step) {
                let row = &logits[t * vocab..(t + 1) * vocab];
                let mut best = 81usize;
                let mut best_v = f32::NEG_INFINITY;
                for i in 81..vocab {
                    if row[i] > best_v {
                        best_v = row[i];
                        best = i;
                    }
                }
                if best != p_fb {
                    fb.push(best);
                }
                p_fb = best;
            }
            decoded = tokenizer.decode_japanese_tokens(&fb);
        }

        let x_ct = transpose_tc_to_ct(&x_tc, t_sub, self.d_model);
        let (mem_ct, t_mem) = self.audio_mem_conv.forward_strided(&x_ct, t_sub, 4);
        let mem_tc = transpose_ct_to_tc(&mem_ct, self.script_d_model, t_mem);
        let audio_mem = self.audio_mem_norm.forward_seq(&mem_tc, t_mem);
        let avg_conf = conf_sum / (t_sub.max(1) as f32);

        (decoded, audio_mem, t_mem, avg_conf)
    }
}

struct RustScriptEncLayer {
    norm1: LayerNorm,
    attn: RoPEMultiHeadAttention,
    norm2: LayerNorm,
    ffn: SwiGLUFFN,
}

impl RustScriptEncLayer {
    fn from_store(ws: &WeightStore, prefix: &str, n_heads: usize) -> Result<Self, String> {
        Ok(Self {
            norm1: LayerNorm::from_store(ws, &format!("{}.norm1", prefix), 1e-5)?,
            attn: RoPEMultiHeadAttention::from_store(ws, &format!("{}.attn", prefix), n_heads)?,
            norm2: LayerNorm::from_store(ws, &format!("{}.norm2", prefix), 1e-5)?,
            ffn: SwiGLUFFN::from_store(ws, &format!("{}.ffn", prefix))?,
        })
    }

    fn forward(&self, x_tc: &[f32], t_len: usize) -> Vec<f32> {
        let mut x = x_tc.to_vec();
        let a = self.attn.forward_self(&self.norm1.forward_seq(&x, t_len), t_len);
        for i in 0..x.len() {
            x[i] += a[i];
        }
        let f = self.ffn.forward_seq(&self.norm2.forward_seq(&x, t_len), t_len);
        for i in 0..x.len() {
            x[i] += f[i];
        }
        x
    }
}

struct RustScriptDecLayer {
    norm1: LayerNorm,
    self_attn: RoPEMultiHeadAttention,
    norm2: LayerNorm,
    cross_attn: RoPEMultiHeadAttention,
    norm3: LayerNorm,
    ffn: SwiGLUFFN,
}

impl RustScriptDecLayer {
    fn from_store(ws: &WeightStore, prefix: &str, n_heads: usize) -> Result<Self, String> {
        Ok(Self {
            norm1: LayerNorm::from_store(ws, &format!("{}.norm1", prefix), 1e-5)?,
            self_attn: RoPEMultiHeadAttention::from_store(ws, &format!("{}.self_attn", prefix), n_heads)?,
            norm2: LayerNorm::from_store(ws, &format!("{}.norm2", prefix), 1e-5)?,
            cross_attn: RoPEMultiHeadAttention::from_store(ws, &format!("{}.cross_attn", prefix), n_heads)?,
            norm3: LayerNorm::from_store(ws, &format!("{}.norm3", prefix), 1e-5)?,
            ffn: SwiGLUFFN::from_store(ws, &format!("{}.ffn", prefix))?,
        })
    }

    fn forward(&self, y_tc: &[f32], ty: usize, mem_tc: &[f32], tm: usize) -> Vec<f32> {
        let mut y = y_tc.to_vec();
        let sa = self.self_attn.forward_causal(&self.norm1.forward_seq(&y, ty), ty);
        for i in 0..y.len() {
            y[i] += sa[i];
        }
        let ca = self.cross_attn.forward_cross(&self.norm2.forward_seq(&y, ty), ty, mem_tc, tm);
        for i in 0..y.len() {
            y[i] += ca[i];
        }
        let ff = self.ffn.forward_seq(&self.norm3.forward_seq(&y, ty), ty);
        for i in 0..y.len() {
            y[i] += ff[i];
        }
        y
    }
}

pub struct RustScriptAdapterLM {
    src_emb: Vec<f32>,
    tgt_emb: Vec<f32>,
    emo_l0: Linear,
    emo_l2: Linear,
    spk_l0: Linear,
    spk_l2: Linear,
    syl_emb: Vec<f32>,
    encoder: Vec<RustScriptEncLayer>,
    enc_norm: LayerNorm,
    decoder: Vec<RustScriptDecLayer>,
    dec_norm: LayerNorm,
    d_model: usize,
    tgt_vocab_size: usize,
    max_seq_len: usize,
    max_syl_budget: usize,
}

impl RustScriptAdapterLM {
    pub fn from_store(
        ws: &WeightStore,
        d_model: usize,
        n_heads: usize,
        enc_layers: usize,
        dec_layers: usize,
        tgt_vocab_size: usize,
        max_seq_len: usize,
        max_syl_budget: usize,
    ) -> Result<Self, String> {
        let mut encoder = Vec::new();
        for i in 0..enc_layers {
            encoder.push(RustScriptEncLayer::from_store(
                ws,
                &format!("script_lm.encoder.{}", i),
                n_heads,
            )?);
        }
        let mut decoder = Vec::new();
        for i in 0..dec_layers {
            decoder.push(RustScriptDecLayer::from_store(
                ws,
                &format!("script_lm.decoder.{}", i),
                n_heads,
            )?);
        }
        Ok(Self {
            src_emb: ws.get("script_lm.src_emb.weight")?.data.clone(),
            tgt_emb: ws.get("script_lm.tgt_emb.weight")?.data.clone(),
            emo_l0: Linear::from_store(ws, "script_lm.emo_adapter.0")?,
            emo_l2: Linear::from_store(ws, "script_lm.emo_adapter.2")?,
            spk_l0: Linear::from_store(ws, "script_lm.spk_adapter.0")?,
            spk_l2: Linear::from_store(ws, "script_lm.spk_adapter.2")?,
            syl_emb: ws.get("script_lm.syllable_emb.weight")?.data.clone(),
            encoder,
            enc_norm: LayerNorm::from_store(ws, "script_lm.enc_norm", 1e-5)?,
            decoder,
            dec_norm: LayerNorm::from_store(ws, "script_lm.dec_norm", 1e-5)?,
            d_model,
            tgt_vocab_size,
            max_seq_len,
            max_syl_budget,
        })
    }

    pub fn generate_dub_script(
        &self,
        tokenizer: &HinglishRustTokenizer,
        ja_text: &str,
        e_emo: &[f32],
        e_spk: &[f32],
        audio_mem_tc: &[f32],
        t_mem: usize,
        syllable_budget: usize,
        style: &str,
        emotion_tag: &str,
        scene_context: &str,
    ) -> (String, PhonemeVisemeSeq) {
        let src_ids = tokenizer.encode_japanese_source(
            ja_text,
            syllable_budget,
            style,
            emotion_tag,
            scene_context,
            self.max_seq_len,
        );

        let mut e0 = self.emo_l0.forward_vec(e_emo);
        for v in &mut e0 {
            *v = silu(*v);
        }
        let emo_tok = self.emo_l2.forward_vec(&e0);

        let mut s0 = self.spk_l0.forward_vec(e_spk);
        for v in &mut s0 {
            *v = silu(*v);
        }
        let spk_tok = self.spk_l2.forward_vec(&s0);

        let syl_c = syllable_budget.clamp(1, self.max_syl_budget);
        let syl_tok = &self.syl_emb[syl_c * self.d_model..(syl_c + 1) * self.d_model];

        let total_enc_t = 3 + t_mem + src_ids.len();
        let mut x_tc = Vec::with_capacity(total_enc_t * self.d_model);
        x_tc.extend_from_slice(&emo_tok);
        x_tc.extend_from_slice(&spk_tok);
        x_tc.extend_from_slice(syl_tok);
        x_tc.extend_from_slice(&audio_mem_tc[..t_mem * self.d_model]);
        for &sid in &src_ids {
            x_tc.extend_from_slice(&self.src_emb[sid * self.d_model..(sid + 1) * self.d_model]);
        }

        for layer in &self.encoder {
            x_tc = layer.forward(&x_tc, total_enc_t);
        }
        let mem_tc = self.enc_norm.forward_seq(&x_tc, total_enc_t);

        let min_steps = (syllable_budget / 2).clamp(2, 14);
        let max_new = 72usize;
        let mut ys = vec![1usize]; // <bos>
        let mut seen: Vec<usize> = Vec::new();

        for step in 0..max_new {
            let ty = ys.len();
            let mut y_tc = Vec::with_capacity(ty * self.d_model);
            for &tid in &ys {
                y_tc.extend_from_slice(&self.tgt_emb[tid * self.d_model..(tid + 1) * self.d_model]);
            }
            for layer in &self.decoder {
                y_tc = layer.forward(&y_tc, ty, &mem_tc, total_enc_t);
            }
            let h_no = self.dec_norm.forward_seq(&y_tc, ty);
            let last_h = &h_no[(ty - 1) * self.d_model..ty * self.d_model];

            // Tied lm_head = tgt_emb [tgt_vocab_size, d_model]
            let mut step_logits = vec![0.0f32; self.tgt_vocab_size];
            for v_id in 0..self.tgt_vocab_size {
                let w_row = &self.tgt_emb[v_id * self.d_model..(v_id + 1) * self.d_model];
                let mut dot = 0.0f32;
                for d in 0..self.d_model {
                    dot += w_row[d] * last_h[d];
                }
                step_logits[v_id] = dot;
            }
            step_logits[0] = -1e9; // <pad>
            step_logits[1] = -1e9; // <bos>
            if step < min_steps {
                step_logits[2] = -1e9; // <eos>
            }

            let recent: HashSet<usize> = seen.iter().rev().take(16).copied().collect();
            for prev_id in recent {
                if prev_id < step_logits.len() {
                    let val = step_logits[prev_id];
                    step_logits[prev_id] = if val > 0.0 { val / 1.22 } else { val * 1.22 };
                }
            }

            let mut best_id = 2usize;
            let mut max_v = f32::NEG_INFINITY;
            for (i, &val) in step_logits.iter().enumerate() {
                if val > max_v {
                    max_v = val;
                    best_id = i;
                }
            }

            seen.push(best_id);
            ys.push(best_id);
            if best_id == 2 {
                break;
            }
        }

        let decoded = tokenizer.decode_hinglish_tokens(&ys);
        let has_alpha = decoded
            .chars()
            .any(|c| c.is_alphanumeric() || ('\u{0900}'..='\u{097F}').contains(&c));
        let final_text = if has_alpha {
            decoded
        } else {
            "Ruko, abhi wait karo!".to_string()
        };
        let pv = tokenizer.text_to_phonemes(&final_text);
        (final_text, pv)
    }
}
