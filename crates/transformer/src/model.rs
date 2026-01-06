use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::fs;

#[derive(Clone, Serialize, Deserialize)]
pub struct GPTConfig {
    pub vocab_size: usize,
    pub max_ctx: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct GPTWeights {
    pub cfg: GPTConfig,
    pub tok_emb: Vec<f32>, // [V * d]
    pub pos_emb: Vec<f32>, // [max_ctx * d]
    pub blocks: Vec<BlockWeights>,
    pub ln_f_g: Vec<f32>,  // [d]
    pub ln_f_b: Vec<f32>,  // [d]
    pub lm_head: Vec<f32>, // [d * V] (row-major: d x V)
}

#[derive(Clone, Serialize, Deserialize)]
pub struct BlockWeights {
    pub ln1_g: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub wq: Vec<f32>,
    pub bq: Vec<f32>,
    pub wk: Vec<f32>,
    pub bk: Vec<f32>,
    pub wv: Vec<f32>,
    pub bv: Vec<f32>,
    pub wo: Vec<f32>,
    pub bo: Vec<f32>,
    pub ln2_g: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>, // [d*d_ff], [d_ff]
    pub w2: Vec<f32>,
    pub b2: Vec<f32>, // [d_ff*d], [d]
}

impl GPTWeights {
    pub fn from_json(path: &str) -> Result<Self> {
        let b = fs::read(path)?;
        let w: GPTWeights = serde_json::from_slice(&b)?;
        validate_shapes(&w)?;
        Ok(w)
    }
}

fn validate_shapes(w: &GPTWeights) -> Result<()> {
    let c = &w.cfg;
    let d = c.d_model;
    if c.n_heads == 0 || d % c.n_heads != 0 {
        return Err(anyhow!("bad n_heads"));
    }
    if w.tok_emb.len() != c.vocab_size * d {
        return Err(anyhow!("tok_emb shape"));
    }
    if w.pos_emb.len() != c.max_ctx * d {
        return Err(anyhow!("pos_emb shape"));
    }
    if w.blocks.len() != c.n_layers {
        return Err(anyhow!("blocks len"));
    }
    if w.ln_f_g.len() != d || w.ln_f_b.len() != d {
        return Err(anyhow!("ln_f shape"));
    }
    if w.lm_head.len() != d * c.vocab_size {
        return Err(anyhow!("lm_head shape"));
    }
    for (i, b) in w.blocks.iter().enumerate() {
        let chk = |name: &str, n: usize, got: usize| -> Result<()> {
            if n != got {
                Err(anyhow!("block {i} {name} expected {n} got {got}"))
            } else {
                Ok(())
            }
        };
        chk("ln1_g", d, b.ln1_g.len())?;
        chk("ln1_b", d, b.ln1_b.len())?;
        chk("wq", d * d, b.wq.len())?;
        chk("bq", d, b.bq.len())?;
        chk("wk", d * d, b.wk.len())?;
        chk("bk", d, b.bk.len())?;
        chk("wv", d * d, b.wv.len())?;
        chk("bv", d, b.bv.len())?;
        chk("wo", d * d, b.wo.len())?;
        chk("bo", d, b.bo.len())?;
        chk("ln2_g", d, b.ln2_g.len())?;
        chk("ln2_b", d, b.ln2_b.len())?;
        chk("w1", d * c.d_ff, b.w1.len())?;
        chk("b1", c.d_ff, b.b1.len())?;
        chk("w2", c.d_ff * d, b.w2.len())?;
        chk("b2", d, b.b2.len())?;
    }
    Ok(())
}

// ---- row-major linear algebra ----

fn matmul(a: &[f32], a_r: usize, a_c: usize, b: &[f32], b_r: usize, b_c: usize) -> Vec<f32> {
    assert_eq!(a_c, b_r);
    let mut out = vec![0.0f32; a_r * b_c];
    for i in 0..a_r {
        for k in 0..a_c {
            let aik = a[i * a_c + k];
            let bk = &b[k * b_c..(k + 1) * b_c];
            let oi = &mut out[i * b_c..(i + 1) * b_c];
            for j in 0..b_c {
                oi[j] += aik * bk[j];
            }
        }
    }
    out
}

fn add_rowwise_bias(x: &mut [f32], rows: usize, cols: usize, b: &[f32]) {
    assert_eq!(b.len(), cols);
    for i in 0..rows {
        let row = &mut x[i * cols..(i + 1) * cols];
        for j in 0..cols {
            row[j] += b[j];
        }
    }
}

fn layernorm(x: &[f32], rows: usize, cols: usize, g: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for i in 0..rows {
        let row = &x[i * cols..(i + 1) * cols];
        let mut mean = 0.0f32;
        for &v in row {
            mean += v;
        }
        mean /= cols as f32;
        let mut var = 0.0f32;
        for &v in row {
            let d = v - mean;
            var += d * d;
        }
        var /= cols as f32;
        let inv = 1.0f32 / (var + eps).sqrt();
        let o = &mut out[i * cols..(i + 1) * cols];
        for j in 0..cols {
            let n = (row[j] - mean) * inv;
            o[j] = n * g[j] + b[j];
        }
    }
    out
}

fn gelu(x: &mut [f32]) {
    for v in x.iter_mut() {
        let a = *v;
        let t = (0.79788456f32 * (a + 0.044715f32 * a * a * a)).tanh();
        *v = 0.5f32 * a * (1.0f32 + t);
    }
}

fn softmax_rows(x: &mut [f32], rows: usize, cols: usize) {
    for i in 0..rows {
        let row = &mut x[i * cols..(i + 1) * cols];
        let mut m = f32::NEG_INFINITY;
        for &v in row.iter() {
            if v > m {
                m = v;
            }
        }
        let mut z = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - m).exp();
            z += *v;
        }
        let inv = 1.0f32 / z;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

fn causal_mask(att: &mut [f32], t: usize) {
    for i in 0..t {
        for j in (i + 1)..t {
            att[i * t + j] = f32::NEG_INFINITY;
        }
    }
}

pub struct GPT {
    pub w: GPTWeights,
}

impl GPT {
    pub fn new(w: GPTWeights) -> Self {
        Self { w }
    }

    pub fn forward_logits_last(&self, token_ids: &[usize]) -> Result<Vec<f32>> {
        let c = &self.w.cfg;
        let t = token_ids.len();
        if t == 0 {
            return Err(anyhow!("empty input"));
        }
        if t > c.max_ctx {
            return Err(anyhow!("ctx too long"));
        }

        let d = c.d_model;
        let v = c.vocab_size;

        let mut x = vec![0.0f32; t * d];
        for (i, &tid) in token_ids.iter().enumerate() {
            let te = &self.w.tok_emb[tid * d..(tid + 1) * d];
            let pe = &self.w.pos_emb[i * d..(i + 1) * d];
            let row = &mut x[i * d..(i + 1) * d];
            for j in 0..d {
                row[j] = te[j] + pe[j];
            }
        }

        for blk in self.w.blocks.iter() {
            let ln1 = layernorm(&x, t, d, &blk.ln1_g, &blk.ln1_b, 1e-5);

            let mut q = matmul(&ln1, t, d, &blk.wq, d, d);
            add_rowwise_bias(&mut q, t, d, &blk.bq);
            let mut k = matmul(&ln1, t, d, &blk.wk, d, d);
            add_rowwise_bias(&mut k, t, d, &blk.bk);
            let mut vv = matmul(&ln1, t, d, &blk.wv, d, d);
            add_rowwise_bias(&mut vv, t, d, &blk.bv);

            let h = c.n_heads;
            let hd = d / h;
            let mut att_out = vec![0.0f32; t * d];

            for head in 0..h {
                let mut qh = vec![0.0f32; t * hd];
                let mut kh = vec![0.0f32; t * hd];
                let mut vh = vec![0.0f32; t * hd];
                for i in 0..t {
                    qh[i * hd..(i + 1) * hd]
                        .copy_from_slice(&q[i * d + head * hd..i * d + (head + 1) * hd]);
                    kh[i * hd..(i + 1) * hd]
                        .copy_from_slice(&k[i * d + head * hd..i * d + (head + 1) * hd]);
                    vh[i * hd..(i + 1) * hd]
                        .copy_from_slice(&vv[i * d + head * hd..i * d + (head + 1) * hd]);
                }

                let mut scores = vec![0.0f32; t * t];
                let scale = 1.0f32 / (hd as f32).sqrt();
                for i in 0..t {
                    let qi = &qh[i * hd..(i + 1) * hd];
                    for j in 0..t {
                        let kj = &kh[j * hd..(j + 1) * hd];
                        let mut dot = 0.0f32;
                        for u in 0..hd {
                            dot += qi[u] * kj[u];
                        }
                        scores[i * t + j] = dot * scale;
                    }
                }

                causal_mask(&mut scores, t);
                softmax_rows(&mut scores, t, t);

                let mut head_out = vec![0.0f32; t * hd];
                for i in 0..t {
                    let oi = &mut head_out[i * hd..(i + 1) * hd];
                    for j in 0..t {
                        let p = scores[i * t + j];
                        let vj = &vh[j * hd..(j + 1) * hd];
                        for u in 0..hd {
                            oi[u] += p * vj[u];
                        }
                    }
                }

                for i in 0..t {
                    att_out[i * d + head * hd..i * d + (head + 1) * hd]
                        .copy_from_slice(&head_out[i * hd..(i + 1) * hd]);
                }
            }

            let mut proj = matmul(&att_out, t, d, &blk.wo, d, d);
            add_rowwise_bias(&mut proj, t, d, &blk.bo);
            for i in 0..t * d {
                x[i] += proj[i];
            }

            let ln2 = layernorm(&x, t, d, &blk.ln2_g, &blk.ln2_b, 1e-5);

            let mut ff = matmul(&ln2, t, d, &blk.w1, d, c.d_ff);
            add_rowwise_bias(&mut ff, t, c.d_ff, &blk.b1);
            gelu(&mut ff);

            let mut back = matmul(&ff, t, c.d_ff, &blk.w2, c.d_ff, d);
            add_rowwise_bias(&mut back, t, d, &blk.b2);
            for i in 0..t * d {
                x[i] += back[i];
            }
        }

        let xln = layernorm(&x, t, c.d_model, &self.w.ln_f_g, &self.w.ln_f_b, 1e-5);
        let last = &xln[(t - 1) * d..t * d];

        let logits = matmul(last, 1, d, &self.w.lm_head, d, v);
        Ok(logits)
    }
}
