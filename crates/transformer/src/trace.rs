use anyhow::Result;
use serde::Serialize;
use std::fs::{self, File};
use std::io::{BufWriter, Write};

use runlock::{canonical_json, cid64_from_parts, sha256_file_hex};

#[derive(Serialize)]
pub struct StepTrace {
    pub step: usize,
    pub topk: Vec<(usize, f32)>, // (token_id, logit)
    pub pick: usize,
    pub entropy: f32,
    pub top1_prob: f32,
    pub margin: f32,
}

pub struct TraceWriters {
    tj: BufWriter<File>,
    curve: BufWriter<File>,
}

impl TraceWriters {
    pub fn new(out_dir: &str) -> Result<Self> {
        fs::create_dir_all(out_dir)?;
        let tj = BufWriter::new(File::create(format!("{out_dir}/trace.jsonl"))?);
        let mut curve = BufWriter::new(File::create(format!("{out_dir}/curve.csv"))?);
        writeln!(curve, "step,entropy,top1_prob,margin,pick")?;
        Ok(Self { tj, curve })
    }

    pub fn write_step(&mut self, s: &StepTrace) -> Result<()> {
        let line = serde_json::to_string(s)?;
        writeln!(self.tj, "{line}")?;
        writeln!(
            self.curve,
            "{},{},{},{},{}",
            s.step, s.entropy, s.top1_prob, s.margin, s.pick
        )?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.tj.flush()?;
        self.curve.flush()?;
        Ok(())
    }
}

#[derive(Serialize)]
pub struct RunLockV01 {
    pub schema: String, // "azim-transformer/run-lock/v0.1"
    pub seed: u64,
    pub decode: serde_json::Value,
    pub prompt_sha256: String,
    pub weights_sha256: String,
    pub vocab_sha256: String,
    pub output_sha256: String,
    pub trace_sha256: String,
    pub curve_sha256: String,
    pub cid: String, // trunc64 sha256(canon(manifest-without-cid))
}

pub fn write_run_lock(
    out_dir: &str,
    seed: u64,
    decode_cfg_json: serde_json::Value,
    prompt_path: &str,
    weights_path: &str,
    vocab_path: &str,
    output_path: &str,
) -> Result<String> {
    let prompt_sha = sha256_file_hex(prompt_path)?;
    let w_sha = sha256_file_hex(weights_path)?;
    let v_sha = sha256_file_hex(vocab_path)?;
    let out_sha = sha256_file_hex(output_path)?;
    let trace_sha = sha256_file_hex(&format!("{out_dir}/trace.jsonl"))?;
    let curve_sha = sha256_file_hex(&format!("{out_dir}/curve.csv"))?;

    let mut man = RunLockV01 {
        schema: "azim-transformer/run-lock/v0.1".to_string(),
        seed,
        decode: decode_cfg_json,
        prompt_sha256: prompt_sha,
        weights_sha256: w_sha,
        vocab_sha256: v_sha,
        output_sha256: out_sha,
        trace_sha256: trace_sha,
        curve_sha256: curve_sha,
        cid: "".to_string(),
    };

    // CID is trunc64(SHA256(canon(manifest-without-cid))) — we implement as trunc64 of canonical bytes.
    let canon0 = canonical_json(&man)?;
    let cid = cid64_from_parts(&[canon0]);
    man.cid = cid.clone();

    let canon = canonical_json(&man)?;
    fs::write(format!("{out_dir}/run_lock.json"), &canon)?;
    Ok(cid)
}
