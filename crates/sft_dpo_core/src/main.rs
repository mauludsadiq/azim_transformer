use anyhow::Result;
use clap::{Parser, Subcommand};
use serde::Deserialize;
use std::fs::File;
use std::io::{BufRead, BufReader};

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    MaskedCe {
        jsonl: String,
    },
    Dpo {
        jsonl: String,
        #[arg(long, default_value_t = 0.1)]
        beta: f32,
    },
}

#[derive(Deserialize)]
struct MaskedCeRow {
    logp_t: Vec<f32>,
    mask_t: Vec<u8>,
}

#[derive(Deserialize)]
struct DpoRow {
    pol_pos: f32,
    pol_neg: f32,
    ref_pos: f32,
    ref_neg: f32,
}

fn main() -> Result<()> {
    let args = Args::parse();
    match args.cmd {
        Cmd::MaskedCe { jsonl } => masked_ce(&jsonl),
        Cmd::Dpo { jsonl, beta } => dpo_loss(&jsonl, beta),
    }
}

fn masked_ce(path: &str) -> Result<()> {
    let f = BufReader::new(File::open(path)?);
    let mut total = 0.0f64;
    let mut count = 0.0f64;

    for line in f.lines() {
        let row: MaskedCeRow = serde_json::from_str(&line?)?;
        let mut s = 0.0f64;
        let mut m = 0.0f64;
        for (lp, mk) in row.logp_t.iter().zip(row.mask_t.iter()) {
            if *mk == 1 {
                s += -(*lp as f64);
                m += 1.0;
            }
        }
        if m > 0.0 {
            total += s;
            count += m;
        }
    }

    let ce = total / count.max(1.0);
    println!("masked_ce_per_token={}", ce);
    Ok(())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn dpo_loss(path: &str, beta: f32) -> Result<()> {
    let f = BufReader::new(File::open(path)?);
    let mut total = 0.0f64;
    let mut n = 0.0f64;

    for line in f.lines() {
        let r: DpoRow = serde_json::from_str(&line?)?;
        let adv = (r.pol_pos - r.pol_neg) - (r.ref_pos - r.ref_neg);
        let z = beta * adv;
        let loss = -(sigmoid(z) as f64).ln();
        total += loss;
        n += 1.0;
    }

    println!("dpo_loss_mean={}", total / n.max(1.0));
    Ok(())
}
