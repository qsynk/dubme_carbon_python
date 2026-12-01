//! Cache-friendly pure-Rust neural network primitives & Safetensors weight loader
//! matching PyTorch CARBON-1 building blocks (`Linear`, `Conv1d`, `ConvNeXt1DBlock`,
//! `AdaLNConvNeXt1DBlock`, `RoPEMultiHeadAttention`, `AttentiveStatsPooling`) 1:1!

use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub struct WeightStore {
    pub tensors: HashMap<String, TensorData>,
}

impl WeightStore {
    pub fn load_safetensors(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("Failed reading {}: {}", path.display(), e))?;
        let st = SafeTensors::deserialize(&bytes).map_err(|e| format!("Safetensors parse error: {}", e))?;
        let mut tensors = HashMap::new();

        for (name, view) in st.tensors() {
            let shape = view.shape().to_vec();
            let raw = view.data();
            let data: Vec<f32> = match view.dtype() {
                Dtype::F32 => raw
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect(),
                _ => return Err(format!("Unsupported dtype {:?} for tensor {}", view.dtype(), name)),
            };
            tensors.insert(name.to_string(), TensorData { shape, data });
        }
        Ok(Self { tensors })
    }

    pub fn get(&self, key: &str) -> Result<&TensorData, String> {
        self.tensors
            .get(key)
            .ok_or_else(|| format!("Missing tensor weight key: '{}'", key))
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn gelu(x: f32) -> f32 {
    // Exact erf-approximation GELU matching PyTorch nn.GELU()
    let cdf = 0.5 * (1.0 + libm_erf_approx(x * std::f32::consts::FRAC_1_SQRT_2));
    x * cdf
}

#[inline]
fn libm_erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[derive(Clone)]
pub struct Linear {
    pub weight: Vec<f32>, // [out_dim, in_dim]
    pub bias: Option<Vec<f32>>,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl Linear {
    pub fn from_store(ws: &WeightStore, prefix: &str) -> Result<Self, String> {
        let w = ws.get(&format!("{}.weight", prefix))?;
        let out_dim = w.shape[0];
        let in_dim = w.shape[1];
        let bias = ws.tensors.get(&format!("{}.bias", prefix)).map(|b| b.data.clone());
        Ok(Self {
            weight: w.data.clone(),
            bias,
            out_dim,
            in_dim,
        })
    }

    /// Forward on single vector [in_dim] -> [out_dim].
    pub fn forward_vec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim];
        for o in 0..self.out_dim {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut sum = self.bias.as_ref().map_or(0.0, |b| b[o]);
            for i in 0..self.in_dim {
                sum += row[i] * x[i];
            }
            out[o] = sum;
        }
        out
    }

    /// Forward over sequence [T, in_dim] -> [T, out_dim].
    pub fn forward_seq(&self, x: &[f32], t_len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t_len * self.out_dim];
        for t in 0..t_len {
            let x_row = &x[t * self.in_dim..(t + 1) * self.in_dim];
            let out_row = &mut out[t * self.out_dim..(t + 1) * self.out_dim];
            for o in 0..self.out_dim {
                let w_row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
                let mut sum = self.bias.as_ref().map_or(0.0, |b| b[o]);
                for i in 0..self.in_dim {
                    sum += w_row[i] * x_row[i];
                }
                out_row[o] = sum;
            }
        }
        out
    }
}

#[derive(Clone)]
pub struct LayerNorm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub dim: usize,
    pub eps: f32,
}

impl LayerNorm {
    pub fn from_store(ws: &WeightStore, prefix: &str, eps: f32) -> Result<Self, String> {
        let w = ws.get(&format!("{}.weight", prefix))?;
        let b = ws.get(&format!("{}.bias", prefix))?;
        Ok(Self {
            dim: w.shape[0],
            weight: w.data.clone(),
            bias: b.data.clone(),
            eps,
        })
    }

    /// Normalize [T, dim] row-major in-place or returning new buffer.
    pub fn forward_seq(&self, x: &[f32], t_len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t_len * self.dim];
        for t in 0..t_len {
            let row = &x[t * self.dim..(t + 1) * self.dim];
            let mean: f32 = row.iter().sum::<f32>() / (self.dim as f32);
            let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (self.dim as f32);
            let inv_std = 1.0 / (var + self.eps).sqrt();
            let o_row = &mut out[t * self.dim..(t + 1) * self.dim];
            for c in 0..self.dim {
                o_row[c] = (row[c] - mean) * inv_std * self.weight[c] + self.bias[c];
            }
        }
        out
    }
}

#[derive(Clone)]
pub struct Conv1d {
    pub weight: Vec<f32>, // [out_ch, in_ch / groups, k]
    pub bias: Option<Vec<f32>>,
    pub out_ch: usize,
    pub in_ch: usize,
    pub kernel_size: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl Conv1d {
    pub fn from_store(
        ws: &WeightStore,
        prefix: &str,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self, String> {
        let w = ws.get(&format!("{}.weight", prefix))?;
        let out_ch = w.shape[0];
        let in_per_group = w.shape[1];
        let kernel_size = w.shape[2];
        let in_ch = in_per_group * groups;
        let bias = ws.tensors.get(&format!("{}.bias", prefix)).map(|b| b.data.clone());
        Ok(Self {
            weight: w.data.clone(),
            bias,
            out_ch,
            in_ch,
            kernel_size,
            padding,
            dilation,
            groups,
        })
    }

    /// Forward on [in_ch, T] -> [out_ch, T] (row-major per channel: x[c * T + t]).
    pub fn forward(&self, x: &[f32], t_len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_ch * t_len];
        if self.groups == self.in_ch && self.out_ch == self.in_ch {
            // Fast path for Depthwise 1D Convolution (used across all ConvNeXt blocks!)
            for c in 0..self.out_ch {
                let w_c = &self.weight[c * self.kernel_size..(c + 1) * self.kernel_size];
                let x_c = &x[c * t_len..(c + 1) * t_len];
                let b_val = self.bias.as_ref().map_or(0.0, |b| b[c]);
                let o_c = &mut out[c * t_len..(c + 1) * t_len];
                for t in 0..t_len {
                    let mut sum = b_val;
                    for k in 0..self.kernel_size {
                        let pos = (t + k * self.dilation) as isize - (self.padding as isize);
                        if pos >= 0 && (pos as usize) < t_len {
                            sum += w_c[k] * x_c[pos as usize];
                        }
                    }
                    o_c[t] = sum;
                }
            }
            return out;
        }

        // Standard 1D Convolution (groups == 1)
        let in_per_g = self.in_ch / self.groups;
        let out_per_g = self.out_ch / self.groups;
        for g in 0..self.groups {
            for oc_local in 0..out_per_g {
                let oc = g * out_per_g + oc_local;
                let b_val = self.bias.as_ref().map_or(0.0, |b| b[oc]);
                for t in 0..t_len {
                    out[oc * t_len + t] = b_val;
                }
                for ic_local in 0..in_per_g {
                    let ic = g * in_per_g + ic_local;
                    let w_slice = &self.weight
                        [(oc * in_per_g + ic_local) * self.kernel_size..(oc * in_per_g + ic_local + 1) * self.kernel_size];
                    let x_ic = &x[ic * t_len..(ic + 1) * t_len];
                    let o_oc = &mut out[oc * t_len..(oc + 1) * t_len];
                    for k in 0..self.kernel_size {
                        let wk = w_slice[k];
                        let offset = (k * self.dilation) as isize - (self.padding as isize);
                        for t in 0..t_len {
                            let pos = (t as isize) + offset;
                            if pos >= 0 && (pos as usize) < t_len {
                                o_oc[t] += wk * x_ic[pos as usize];
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Strided 1D convolution on [in_ch, t_len] -> ([out_ch, t_out], t_out) matching PyTorch Conv1d.
    pub fn forward_strided(&self, x: &[f32], t_len: usize, stride: usize) -> (Vec<f32>, usize) {
        let st = stride.max(1);
        if st == 1 {
            return (self.forward(x, t_len), t_len);
        }
        let eff_k = self.dilation * (self.kernel_size - 1) + 1;
        let padded = t_len + 2 * self.padding;
        let t_out = if padded >= eff_k {
            (padded - eff_k) / st + 1
        } else {
            1
        };
        let mut out = vec![0.0f32; self.out_ch * t_out];
        let in_per_g = self.in_ch / self.groups;
        let out_per_g = self.out_ch / self.groups;

        for g in 0..self.groups {
            for oc_local in 0..out_per_g {
                let oc = g * out_per_g + oc_local;
                let b_val = self.bias.as_ref().map_or(0.0, |b| b[oc]);
                for to in 0..t_out {
                    out[oc * t_out + to] = b_val;
                }
                for ic_local in 0..in_per_g {
                    let ic = g * in_per_g + ic_local;
                    let w_slice = &self.weight[(oc * in_per_g + ic_local) * self.kernel_size
                        ..(oc * in_per_g + ic_local + 1) * self.kernel_size];
                    let x_ic = &x[ic * t_len..(ic + 1) * t_len];
                    let o_oc = &mut out[oc * t_out..(oc + 1) * t_out];
                    for k in 0..self.kernel_size {
                        let wk = w_slice[k];
                        let k_off = (k * self.dilation) as isize - (self.padding as isize);
                        for to in 0..t_out {
                            let pos = (to * st) as isize + k_off;
                            if pos >= 0 && (pos as usize) < t_len {
                                o_oc[to] += wk * x_ic[pos as usize];
                            }
                        }
                    }
                }
            }
        }
        (out, t_out)
    }
}

pub fn transpose_ct_to_tc(x: &[f32], c_dim: usize, t_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c_dim * t_len];
    for c in 0..c_dim {
        for t in 0..t_len {
            out[t * c_dim + c] = x[c * t_len + t];
        }
    }
    out
}

pub fn transpose_tc_to_ct(x: &[f32], t_len: usize, c_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c_dim * t_len];
    for t in 0..t_len {
        for c in 0..c_dim {
            out[c * t_len + t] = x[t * c_dim + c];
        }
    }
    out
}

#[derive(Clone)]
pub struct ConvNeXt1DBlock {
    pub dwconv: Conv1d,
    pub norm: LayerNorm,
    pub pwconv1: Linear,
    pub pwconv2: Linear,
    pub gamma: Vec<f32>,
    pub dim: usize,
}

impl ConvNeXt1DBlock {
    pub fn from_store(ws: &WeightStore, prefix: &str, kernel_size: usize, dilation: usize) -> Result<Self, String> {
        let g = ws.get(&format!("{}.gamma", prefix))?;
        let dim = g.shape[0];
        let padding = (kernel_size - 1) * dilation / 2;
        Ok(Self {
            dwconv: Conv1d::from_store(ws, &format!("{}.dwconv", prefix), padding, dilation, dim)?,
            norm: LayerNorm::from_store(ws, &format!("{}.norm", prefix), 1e-6)?,
            pwconv1: Linear::from_store(ws, &format!("{}.pwconv1", prefix))?,
            pwconv2: Linear::from_store(ws, &format!("{}.pwconv2", prefix))?,
            gamma: g.data.clone(),
            dim,
        })
    }

    pub fn forward(&self, x_ct: &[f32], t_len: usize) -> Vec<f32> {
        let h_ct = self.dwconv.forward(x_ct, t_len);
        let h_tc = transpose_ct_to_tc(&h_ct, self.dim, t_len);
        let h_norm = self.norm.forward_seq(&h_tc, t_len);
        let mut h1 = self.pwconv1.forward_seq(&h_norm, t_len);
        for v in &mut h1 {
            *v = gelu(*v);
        }
        let mut h2 = self.pwconv2.forward_seq(&h1, t_len);
        for t in 0..t_len {
            for c in 0..self.dim {
                h2[t * self.dim + c] *= self.gamma[c];
            }
        }
        let delta_ct = transpose_tc_to_ct(&h2, t_len, self.dim);
        let mut out = vec![0.0f32; self.dim * t_len];
        for i in 0..out.len() {
            out[i] = x_ct[i] + delta_ct[i];
        }
        out
    }
}

#[derive(Clone)]
pub struct AdaLNConvNeXt1DBlock {
    pub dwconv: Conv1d,
    pub norm: LayerNorm,
    pub ada_proj: Linear,
    pub pwconv1: Linear,
    pub pwconv2: Linear,
    pub dim: usize,
}

impl AdaLNConvNeXt1DBlock {
    pub fn from_store(ws: &WeightStore, prefix: &str, kernel_size: usize, dilation: usize) -> Result<Self, String> {
        let norm = LayerNorm::from_store(ws, &format!("{}.norm", prefix), 1e-6)?;
        let dim = norm.dim;
        let padding = (kernel_size - 1) * dilation / 2;
        Ok(Self {
            dwconv: Conv1d::from_store(ws, &format!("{}.dwconv", prefix), padding, dilation, dim)?,
            norm,
            ada_proj: Linear::from_store(ws, &format!("{}.ada_proj", prefix))?,
            pwconv1: Linear::from_store(ws, &format!("{}.pwconv1", prefix))?,
            pwconv2: Linear::from_store(ws, &format!("{}.pwconv2", prefix))?,
            dim,
        })
    }

    pub fn forward(&self, x_ct: &[f32], cond: &[f32], t_len: usize) -> Vec<f32> {
        let cond_silu: Vec<f32> = cond.iter().map(|&v| silu(v)).collect();
        let ssg = self.ada_proj.forward_vec(&cond_silu);
        let shift = &ssg[0..self.dim];
        let scale = &ssg[self.dim..2 * self.dim];
        let gate = &ssg[2 * self.dim..3 * self.dim];

        let h_ct = self.dwconv.forward(x_ct, t_len);
        let h_tc = transpose_ct_to_tc(&h_ct, self.dim, t_len);
        let mut h_norm = self.norm.forward_seq(&h_tc, t_len);
        for t in 0..t_len {
            for c in 0..self.dim {
                h_norm[t * self.dim + c] = h_norm[t * self.dim + c] * (1.0 + scale[c]) + shift[c];
            }
        }
        let mut h1 = self.pwconv1.forward_seq(&h_norm, t_len);
        for v in &mut h1 {
            *v = gelu(*v);
        }
        let mut h2 = self.pwconv2.forward_seq(&h1, t_len);
        for t in 0..t_len {
            for c in 0..self.dim {
                h2[t * self.dim + c] *= 1.0 + gate[c];
            }
        }
        let delta_ct = transpose_tc_to_ct(&h2, t_len, self.dim);
        let mut out = vec![0.0f32; self.dim * t_len];
        for i in 0..out.len() {
            out[i] = x_ct[i] + delta_ct[i];
        }
        out
    }
}

#[derive(Clone)]
pub struct RoPEMultiHeadAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub out_proj: Linear,
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
}

impl RoPEMultiHeadAttention {
    pub fn from_store(ws: &WeightStore, prefix: &str, n_heads: usize) -> Result<Self, String> {
        let q_proj = Linear::from_store(ws, &format!("{}.q_proj", prefix))?;
        let d_model = q_proj.out_dim;
        Ok(Self {
            q_proj,
            k_proj: Linear::from_store(ws, &format!("{}.k_proj", prefix))?,
            v_proj: Linear::from_store(ws, &format!("{}.v_proj", prefix))?,
            out_proj: Linear::from_store(ws, &format!("{}.out_proj", prefix))?,
            d_model,
            n_heads,
            head_dim: d_model / n_heads,
        })
    }

    fn apply_rope_inplace(&self, qk: &mut [f32], t_len: usize) {
        let half = self.head_dim / 2;
        if half == 0 {
            return;
        }
        for t in 0..t_len {
            for h in 0..self.n_heads {
                let base = t * self.d_model + h * self.head_dim;
                for i in 0..half {
                    let inv_freq = 1.0 / 10000.0f32.powf((i as f32) / (half as f32));
                    let angle = (t as f32) * inv_freq;
                    let (s, c) = angle.sin_cos();
                    let x1 = qk[base + i];
                    let x2 = qk[base + half + i];
                    qk[base + i] = x1 * c - x2 * s;
                    qk[base + half + i] = x1 * s + x2 * c;
                }
            }
        }
    }

    /// Self-attention over [T, d_model] -> [T, d_model].
    pub fn forward_self(&self, x_tc: &[f32], t_len: usize) -> Vec<f32> {
        let mut q = self.q_proj.forward_seq(x_tc, t_len);
        let mut k = self.k_proj.forward_seq(x_tc, t_len);
        let v = self.v_proj.forward_seq(x_tc, t_len);

        self.apply_rope_inplace(&mut q, t_len);
        self.apply_rope_inplace(&mut k, t_len);

        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let mut ctx = vec![0.0f32; t_len * self.d_model];

        for h in 0..self.n_heads {
            let h_off = h * self.head_dim;
            for ti in 0..t_len {
                let mut scores = vec![0.0f32; t_len];
                let mut max_s = f32::NEG_INFINITY;
                for tj in 0..t_len {
                    let mut dot = 0.0f32;
                    for d in 0..self.head_dim {
                        dot += q[ti * self.d_model + h_off + d] * k[tj * self.d_model + h_off + d];
                    }
                    let s = dot * scale;
                    scores[tj] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                let inv_d = 1.0 / denom.max(1e-9);
                for tj in 0..t_len {
                    let w = scores[tj] * inv_d;
                    for d in 0..self.head_dim {
                        ctx[ti * self.d_model + h_off + d] += w * v[tj * self.d_model + h_off + d];
                    }
                }
            }
        }
        self.out_proj.forward_seq(&ctx, t_len)
    }

    /// Causal RoPE self-attention over [T, d_model] -> [T, d_model].
    pub fn forward_causal(&self, x_tc: &[f32], t_len: usize) -> Vec<f32> {
        let mut q = self.q_proj.forward_seq(x_tc, t_len);
        let mut k = self.k_proj.forward_seq(x_tc, t_len);
        let v = self.v_proj.forward_seq(x_tc, t_len);

        self.apply_rope_inplace(&mut q, t_len);
        self.apply_rope_inplace(&mut k, t_len);

        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let mut ctx = vec![0.0f32; t_len * self.d_model];

        for h in 0..self.n_heads {
            let h_off = h * self.head_dim;
            for ti in 0..t_len {
                let valid_len = ti + 1;
                let mut scores = vec![0.0f32; valid_len];
                let mut max_s = f32::NEG_INFINITY;
                for tj in 0..valid_len {
                    let mut dot = 0.0f32;
                    for d in 0..self.head_dim {
                        dot += q[ti * self.d_model + h_off + d] * k[tj * self.d_model + h_off + d];
                    }
                    let s = dot * scale;
                    scores[tj] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                let inv_d = 1.0 / denom.max(1e-9);
                for tj in 0..valid_len {
                    let w = scores[tj] * inv_d;
                    for d in 0..self.head_dim {
                        ctx[ti * self.d_model + h_off + d] += w * v[tj * self.d_model + h_off + d];
                    }
                }
            }
        }
        self.out_proj.forward_seq(&ctx, t_len)
    }

    /// Cross-attention (without RoPE, matching DecoderLayer.cross_attn) [Tq, D] x [Tk, D] -> [Tq, D].
    pub fn forward_cross(&self, q_tc: &[f32], tq: usize, kv_tc: &[f32], tk: usize) -> Vec<f32> {
        let q = self.q_proj.forward_seq(q_tc, tq);
        let k = self.k_proj.forward_seq(kv_tc, tk);
        let v = self.v_proj.forward_seq(kv_tc, tk);

        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let mut ctx = vec![0.0f32; tq * self.d_model];

        for h in 0..self.n_heads {
            let h_off = h * self.head_dim;
            for ti in 0..tq {
                let mut scores = vec![0.0f32; tk];
                let mut max_s = f32::NEG_INFINITY;
                for tj in 0..tk {
                    let mut dot = 0.0f32;
                    for d in 0..self.head_dim {
                        dot += q[ti * self.d_model + h_off + d] * k[tj * self.d_model + h_off + d];
                    }
                    let s = dot * scale;
                    scores[tj] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                let inv_d = 1.0 / denom.max(1e-9);
                for tj in 0..tk {
                    let w = scores[tj] * inv_d;
                    for d in 0..self.head_dim {
                        ctx[ti * self.d_model + h_off + d] += w * v[tj * self.d_model + h_off + d];
                    }
                }
            }
        }
        self.out_proj.forward_seq(&ctx, tq)
    }
}

#[derive(Clone)]
pub struct SwiGLUFFN {
    pub w_gate: Linear,
    pub w_val: Linear,
    pub w_out: Linear,
}

impl SwiGLUFFN {
    pub fn from_store(ws: &WeightStore, prefix: &str) -> Result<Self, String> {
        Ok(Self {
            w_gate: Linear::from_store(ws, &format!("{}.w_gate", prefix))?,
            w_val: Linear::from_store(ws, &format!("{}.w_val", prefix))?,
            w_out: Linear::from_store(ws, &format!("{}.w_out", prefix))?,
        })
    }

    pub fn forward_seq(&self, x_tc: &[f32], t_len: usize) -> Vec<f32> {
        let mut g = self.w_gate.forward_seq(x_tc, t_len);
        let v = self.w_val.forward_seq(x_tc, t_len);
        for i in 0..g.len() {
            g[i] = silu(g[i]) * v[i];
        }
        self.w_out.forward_seq(&g, t_len)
    }
}
