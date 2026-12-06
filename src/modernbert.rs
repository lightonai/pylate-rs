use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use candle_nn::{
    embedding, layer_norm_no_bias, linear, linear_no_bias, ops::softmax, Embedding, LayerNorm,
    Linear, Module, VarBuilder,
};
use serde::Deserialize;

use std::collections::HashMap;
use std::sync::Arc;

// This module has been adapted from the `candle` library in order to properly fit the PyLate format.

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f64,
    pub pad_token_id: u32,
    pub global_attn_every_n_layers: usize,
    pub global_rope_theta: f64,
    pub local_attention: usize,
    pub local_rope_theta: f64,
    #[serde(default)]
    #[serde(flatten)]
    pub classifier_config: Option<ClassifierConfig>,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Copy, Default)]
#[serde(rename_all = "lowercase")]
pub enum ClassifierPooling {
    #[default]
    CLS,
    MEAN,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ClassifierConfig {
    pub id2label: HashMap<String, String>,
    pub label2id: HashMap<String, String>,
    pub classifier_pooling: ClassifierPooling,
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    fn new(dtype: DType, config: &Config, rope_theta: f64, dev: &Device) -> Result<Self> {
        let dim = config.hidden_size / config.num_attention_heads;
        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?.to_dtype(dtype)?;
        let max_seq_len = config.max_position_embeddings;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(dtype)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?,
            cos: freqs.cos()?,
        })
    }

    fn apply_rotary_emb_qkv(&self, q: &Tensor, k: &Tensor) -> Result<(Tensor, Tensor)> {
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &self.cos, &self.sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &self.cos, &self.sin)?;
        Ok((q_embed, k_embed))
    }
}

#[derive(Clone)]
struct ModernBertAttention {
    qkv: Linear,
    proj: Linear,
    num_attention_heads: usize,
    attention_head_size: usize,
    rotary_emb: Arc<RotaryEmbedding>,
}

impl ModernBertAttention {
    fn load(vb: VarBuilder, config: &Config, rotary_emb: Arc<RotaryEmbedding>) -> Result<Self> {
        let num_attention_heads = config.num_attention_heads;
        let attention_head_size = config.hidden_size / config.num_attention_heads;

        let qkv = linear_no_bias(config.hidden_size, config.hidden_size * 3, vb.pp("Wqkv"))?;
        let proj = linear_no_bias(config.hidden_size, config.hidden_size, vb.pp("Wo"))?;

        Ok(Self {
            qkv,
            proj,
            num_attention_heads,
            attention_head_size,
            rotary_emb,
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: &Tensor,
        local_half_window: Option<usize>,
        pad_bias_1d: Option<&Tensor>,
        local_rel_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let xs = hidden_states.clone();
        let (b, seq_len, d) = xs.dims3()?;
        let qkv = xs
            .apply(&self.qkv)?
            .reshape((
                b,
                seq_len,
                3,
                self.num_attention_heads,
                self.attention_head_size,
            ))?
            .permute((2, 0, 3, 1, 4))?;

        let q = qkv.get(0)?;
        let k = qkv.get(1)?;
        let v = qkv.get(2)?;

        let (q, k) = self.rotary_emb.apply_rotary_emb_qkv(&q, &k)?;

        let scale = (self.attention_head_size as f64).powf(-0.5);
        let q = (q * scale)?;

        let xs = match (local_half_window, pad_bias_1d, local_rel_mask) {
            (Some(w), Some(pad_bias), Some(rel_mask)) if w > 0 && seq_len > 3 * w => {
                chunked_sliding_window_attention(&q, &k, &v, pad_bias, rel_mask, w)?
            },
            _ => {
                let att = q.matmul(&k.transpose(D::Minus2, D::Minus1)?)?;
                let att = att.broadcast_add(attention_mask)?;
                let att = softmax(&att, D::Minus1)?;
                att.matmul(&v)?
            },
        };

        let xs = xs.transpose(1, 2)?.reshape((b, seq_len, d))?;
        let xs = xs.apply(&self.proj)?;
        let xs = xs.reshape((b, seq_len, d))?;

        Ok(xs)
    }
}

/// Exact chunked sliding-window attention in O(N * 3*half_w) time and memory.
/// Every query in chunk `c` (`[c*w .. (c+1)*w)`) can only attend within `±w`,
/// so its keys/values lie entirely inside `[max(0, c*w - w) .. min(N, (c+2)*w))`.
fn chunked_sliding_window_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    pad_bias_1d: &Tensor,
    interior_rel_mask: &Tensor,
    w: usize,
) -> Result<Tensor> {
    let (b, h, seq_len, head_dim) = q.dims4()?;
    let n_chunks = seq_len.div_ceil(w);
    let mut outs = Vec::with_capacity(n_chunks);

    for c in 0..n_chunks {
        let q_start = c * w;
        let q_end = (q_start + w).min(seq_len);
        let q_len = q_end - q_start;

        let k_start = q_start.saturating_sub(w);
        let k_end = (q_end + w).min(seq_len);
        let k_len = k_end - k_start;

        let qc = q.narrow(2, q_start, q_len)?.contiguous()?;
        let kc = k.narrow(2, k_start, k_len)?.contiguous()?;
        let vc = v.narrow(2, k_start, k_len)?.contiguous()?;

        let att = qc.matmul(&kc.transpose(D::Minus2, D::Minus1)?)?;
        let pb = pad_bias_1d.narrow(3, k_start, k_len)?;

        let q_offset_in_k = q_start - k_start;
        let m_col_start = w - q_offset_in_k;
        let rel = interior_rel_mask
            .narrow(2, 0, q_len)?
            .narrow(3, m_col_start, k_len)?;

        let att = att.broadcast_add(&pb)?.broadcast_add(&rel)?;
        let att = softmax(&att, D::Minus1)?;
        outs.push(att.matmul(&vc)?);
    }

    let refs: Vec<&Tensor> = outs.iter().collect();
    Tensor::cat(&refs, 2)?.reshape((b, h, seq_len, head_dim))
}

/// Precompute the fixed (1, 1, w, 3*w) relative-distance mask for chunked sliding-window attention.
fn build_chunked_local_mask(half_w: usize, dtype: DType, device: &Device) -> Result<Tensor> {
    let kw = 3 * half_w;
    let mut mask = vec![0.0f32; half_w * kw];
    for i in 0..half_w {
        let qi = (half_w + i) as i32;
        for j in 0..kw {
            if (j as i32 - qi).abs() > half_w as i32 {
                mask[i * kw + j] = f32::NEG_INFINITY;
            }
        }
    }
    Tensor::from_slice(&mask, (1, 1, half_w, kw), device)?.to_dtype(dtype)
}

#[derive(Clone)]
pub struct ModernBertMLP {
    wi: Linear,
    wo: Linear,
}

impl ModernBertMLP {
    fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        let wi = linear_no_bias(
            config.hidden_size,
            config.intermediate_size * 2,
            vb.pp("Wi"),
        )?;
        let wo = linear_no_bias(config.intermediate_size, config.hidden_size, vb.pp("Wo"))?;
        Ok(Self { wi, wo })
    }
}

impl Module for ModernBertMLP {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs.apply(&self.wi)?;
        let xs = xs.chunk(2, D::Minus1)?;
        let xs = (&xs[0].gelu_erf()? * &xs[1])?.apply(&self.wo)?; // GeGLU
        Ok(xs)
    }
}

#[derive(Clone)]
pub struct ModernBertLayer {
    attn: ModernBertAttention,
    mlp: ModernBertMLP,
    attn_norm: Option<LayerNorm>,
    mlp_norm: LayerNorm,
    uses_local_attention: bool,
}

impl ModernBertLayer {
    fn load(
        vb: VarBuilder,
        config: &Config,
        rotary_emb: Arc<RotaryEmbedding>,
        uses_local_attention: bool,
    ) -> Result<Self> {
        let attn = ModernBertAttention::load(vb.pp("attn"), config, rotary_emb)?;
        let mlp = ModernBertMLP::load(vb.pp("mlp"), config)?;
        let attn_norm = layer_norm_no_bias(
            config.hidden_size,
            config.layer_norm_eps,
            vb.pp("attn_norm"),
        )
        .ok();
        let mlp_norm =
            layer_norm_no_bias(config.hidden_size, config.layer_norm_eps, vb.pp("mlp_norm"))?;
        Ok(Self {
            attn,
            mlp,
            attn_norm,
            mlp_norm,
            uses_local_attention,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        global_attention_mask: &Tensor,
        combined_local_mask: Option<&Tensor>,
        local_half_window: Option<usize>,
        pad_bias_1d: Option<&Tensor>,
        local_rel_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let residual = xs.clone();
        let mut xs = xs.clone();
        if let Some(norm) = &self.attn_norm {
            xs = xs.apply(norm)?;
        }

        let (attention_mask, hw, pb, rel) = if self.uses_local_attention {
            (
                combined_local_mask.unwrap_or(global_attention_mask),
                local_half_window,
                pad_bias_1d,
                local_rel_mask,
            )
        } else {
            (global_attention_mask, None, None, None)
        };
        let xs = self.attn.forward(&xs, attention_mask, hw, pb, rel)?;
        let xs = (xs + residual)?;
        let mlp_out = xs.apply(&self.mlp_norm)?.apply(&self.mlp)?;
        let xs = (xs + mlp_out)?;
        Ok(xs)
    }
}

#[derive(Clone)]
pub struct ModernBertHead {
    dense: Linear,
    norm: LayerNorm,
}

impl ModernBertHead {
    fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        let dense = linear_no_bias(config.hidden_size, config.hidden_size, vb.pp("dense"))?;
        let norm = layer_norm_no_bias(config.hidden_size, config.layer_norm_eps, vb.pp("norm"))?;
        Ok(Self { dense, norm })
    }
}

impl Module for ModernBertHead {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs.apply(&self.dense)?.gelu_erf()?.apply(&self.norm)?;
        Ok(xs)
    }
}

#[derive(Clone)]
pub struct ModernBertDecoder {
    decoder: Linear,
}

impl ModernBertDecoder {
    fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        // The decoder weights are tied with the embeddings layer weights
        let decoder_weights = vb.get(
            (config.vocab_size, config.hidden_size),
            "embeddings.tok_embeddings.weight",
        )?;
        let decoder_bias = vb.get(config.vocab_size, "decoder.bias")?;
        let decoder = Linear::new(decoder_weights, Some(decoder_bias));
        Ok(Self { decoder })
    }
}

impl Module for ModernBertDecoder {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs.apply(&self.decoder)?;
        Ok(xs)
    }
}

// Global attention mask calculated from padded token inputs
fn prepare_4d_attention_mask(
    mask: &Tensor,
    dtype: DType,
    tgt_len: Option<usize>,
) -> Result<Tensor> {
    let bsz = mask.dim(0)?;
    let src_len = mask.dim(1)?;
    let tgt_len = tgt_len.unwrap_or(src_len);

    let expanded_mask = mask
        .unsqueeze(1)?
        .unsqueeze(2)?
        .expand((bsz, 1, tgt_len, src_len))?
        .to_dtype(dtype)?;

    let inverted_mask = (1.0 - expanded_mask)?;

    (inverted_mask * f32::MIN as f64)?.to_dtype(dtype)
}

// Attention mask caused by the sliding window
fn get_local_attention_mask(
    seq_len: usize,
    max_distance: usize,
    device: &Device,
) -> Result<Tensor> {
    let mask: Vec<_> = (0..seq_len)
        .flat_map(|i| {
            (0..seq_len).map(move |j| {
                if (j as i32 - i as i32).abs() > max_distance as i32 {
                    f32::NEG_INFINITY
                } else {
                    0.
                }
            })
        })
        .collect();
    Tensor::from_slice(&mask, (seq_len, seq_len), device)
}

// ModernBERT backbone
#[derive(Clone)]
pub struct ModernBert {
    word_embeddings: Embedding,
    norm: LayerNorm,
    layers: Vec<ModernBertLayer>,
    final_norm: LayerNorm,
    local_attention_size: usize,
}

impl ModernBert {
    pub fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        let word_embeddings = embedding(
            config.vocab_size,
            config.hidden_size,
            vb.pp("embeddings.tok_embeddings"),
        )?;
        let norm = layer_norm_no_bias(
            config.hidden_size,
            config.layer_norm_eps,
            vb.pp("embeddings.norm"),
        )?;
        let global_rotary_emb = Arc::new(RotaryEmbedding::new(
            vb.dtype(),
            config,
            config.global_rope_theta,
            vb.device(),
        )?);
        let local_rotary_emb = Arc::new(RotaryEmbedding::new(
            vb.dtype(),
            config,
            config.local_rope_theta,
            vb.device(),
        )?);

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer_id in 0..config.num_hidden_layers {
            let layer_uses_local_attention = layer_id % config.global_attn_every_n_layers != 0;
            layers.push(ModernBertLayer::load(
                vb.pp(format!("layers.{layer_id}")),
                config,
                if layer_uses_local_attention {
                    local_rotary_emb.clone()
                } else {
                    global_rotary_emb.clone()
                },
                layer_uses_local_attention,
            )?);
        }

        let final_norm = layer_norm_no_bias(
            config.hidden_size,
            config.layer_norm_eps,
            vb.pp("final_norm"),
        )?;

        Ok(Self {
            word_embeddings,
            norm,
            layers,
            final_norm,
            local_attention_size: config.local_attention,
        })
    }

    pub fn forward(&self, xs: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (bsz, seq_len) = xs.dims2()?;
        let mut xs = xs.apply(&self.word_embeddings)?.apply(&self.norm)?;
        let dtype = xs.dtype();
        let dev = xs.device();

        let global_attention_mask = prepare_4d_attention_mask(mask, dtype, None)?.to_device(dev)?;
        let half_w = self.local_attention_size / 2;

        // For long sequences (seq_len > 3 * half_w), use O(N * 3*half_w) chunked sliding-window
        // attention; for short sequences, precompute the combined local+global mask once instead of
        // re-broadcasting it on every local layer.
        let use_chunked = half_w > 0 && seq_len > 3 * half_w;
        let (combined_local_mask, pad_bias_1d, local_rel_mask) = if use_chunked {
            let pad_1d = ((1.0 - mask.to_dtype(dtype)?)? * f32::MIN as f64)?
                .reshape((bsz, 1, 1, seq_len))?
                .to_device(dev)?;
            let rel = build_chunked_local_mask(half_w, dtype, dev)?;
            (None, Some(pad_1d), Some(rel))
        } else {
            let local_mask = get_local_attention_mask(seq_len, half_w, dev)?.to_dtype(dtype)?;
            let combined = global_attention_mask.broadcast_add(&local_mask)?;
            (Some(combined), None, None)
        };

        for layer in self.layers.iter() {
            xs = layer.forward(
                &xs,
                &global_attention_mask,
                combined_local_mask.as_ref(),
                Some(half_w),
                pad_bias_1d.as_ref(),
                local_rel_mask.as_ref(),
            )?;
        }
        let xs = xs.apply(&self.final_norm)?;
        Ok(xs)
    }
}

// ModernBERT for the fill-mask task
#[derive(Clone)]
pub struct ModernBertForMaskedLM {
    model: ModernBert,
    decoder: ModernBertDecoder,
    head: ModernBertHead,
}

impl ModernBertForMaskedLM {
    pub fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        let model = ModernBert::load(vb.clone(), config)?;
        let decoder = ModernBertDecoder::load(vb.clone(), config)?;
        let head = ModernBertHead::load(vb.pp("head"), config)?;
        Ok(Self {
            model,
            decoder,
            head,
        })
    }

    pub fn forward(&self, xs: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let xs = self
            .model
            .forward(xs, mask)?
            .apply(&self.head)?
            .apply(&self.decoder)?;
        Ok(xs)
    }
}

#[derive(Clone)]
pub struct ModernBertClassifier {
    classifier: Linear,
}

impl ModernBertClassifier {
    fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        // The decoder weights are tied with the embeddings layer weights
        let classifier = linear(
            config.hidden_size,
            config
                .classifier_config
                .as_ref()
                .map(|cc| cc.id2label.len())
                .unwrap_or_default(),
            vb.pp("classifier"),
        )?;
        Ok(Self { classifier })
    }
}

impl Module for ModernBertClassifier {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs.apply(&self.classifier)?;
        softmax(&xs, D::Minus1)
    }
}

#[derive(Clone)]
pub struct ModernBertForSequenceClassification {
    model: ModernBert,
    head: ModernBertHead,
    classifier: ModernBertClassifier,
    classifier_pooling: ClassifierPooling,
}

impl ModernBertForSequenceClassification {
    pub fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        let model = ModernBert::load(vb.clone(), config)?;
        let classifier = ModernBertClassifier::load(vb.clone(), config)?;
        let head = ModernBertHead::load(vb.pp("head"), config)?;
        Ok(Self {
            model,
            head,
            classifier,
            classifier_pooling: config
                .classifier_config
                .as_ref()
                .map(|cc| cc.classifier_pooling)
                .unwrap_or_default(),
        })
    }

    pub fn forward(&self, xs: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let output = self.model.forward(xs, mask)?;
        let last_hidden_state = match self.classifier_pooling {
            ClassifierPooling::CLS => output.i((.., .., 0))?,
            ClassifierPooling::MEAN => {
                let unsqueezed_mask = &mask.unsqueeze(D::Minus1)?.to_dtype(DType::F32)?;
                let sum_output = output.broadcast_mul(unsqueezed_mask)?.sum(1)?;
                sum_output.broadcast_div(&mask.sum_keepdim(1)?.to_dtype(DType::F32)?)?
            },
        };
        let xs = self
            .head
            .forward(&last_hidden_state)?
            .apply(&self.classifier)?;
        Ok(xs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_sliding_window_matches_dense_masked_attention() -> Result<()> {
        let dev = Device::Cpu;
        let (b, h, d, half_w) = (2usize, 4usize, 32usize, 64usize);

        for &seq_len in &[193usize, 257, 512] {
            let q = Tensor::randn(0f32, 0.5, (b, h, seq_len, d), &dev)?;
            let k = Tensor::randn(0f32, 0.5, (b, h, seq_len, d), &dev)?;
            let v = Tensor::randn(0f32, 0.5, (b, h, seq_len, d), &dev)?;

            // Mix two different valid lengths in the batch to exercise padding masks.
            let mut mask_vals = vec![0.0f32; b * seq_len];
            for i in 0..(seq_len * 9 / 10) {
                mask_vals[i] = 1.0;
            }
            for i in 0..(seq_len * 2 / 3) {
                mask_vals[seq_len + i] = 1.0;
            }
            let mask_2d = Tensor::from_slice(&mask_vals, (b, seq_len), &dev)?;

            let scale = (d as f64).powf(-0.5);
            let q_s = (&q * scale)?;

            // Reference: dense O(N^2) masked attention.
            let gmask = prepare_4d_attention_mask(&mask_2d, DType::F32, None)?;
            let lmask = get_local_attention_mask(seq_len, half_w, &dev)?;
            let full_mask = gmask.broadcast_add(&lmask)?;
            let att_ref = q_s
                .matmul(&k.transpose(D::Minus2, D::Minus1)?)?
                .broadcast_add(&full_mask)?;
            let out_ref = softmax(&att_ref, D::Minus1)?.matmul(&v)?;

            // Candidate: O(N * 3*half_w) chunked sliding-window attention.
            let pad_1d = ((1.0 - &mask_2d)? * f32::MIN as f64)?.reshape((b, 1, 1, seq_len))?;
            let rel = build_chunked_local_mask(half_w, DType::F32, &dev)?;
            let out_swa = chunked_sliding_window_attention(&q_s, &k, &v, &pad_1d, &rel, half_w)?;

            let max_err: f32 = (out_ref - out_swa)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar()?;
            assert!(
                max_err < 1e-5,
                "seq_len={seq_len}: chunked SWA diverged from dense reference (max_err={max_err})"
            );
        }
        Ok(())
    }
}
