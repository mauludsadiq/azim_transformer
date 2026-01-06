use anyhow::Result;
use clap::Parser;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::fs;
use std::path::Path;

use transformer::model::{BlockWeights, GPTConfig, GPTWeights};
use transformer::vocab::Vocab;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "artifacts")]
    out: String,
    #[arg(long, default_value_t = 7)]
    seed: u64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    fs::create_dir_all(&args.out)?;

    let mut rng = StdRng::seed_from_u64(args.seed);

    // Tiny config (demo)
    let cfg = GPTConfig {
        vocab_size: 32,
        max_ctx: 64,
        d_model: 32,
        n_heads: 4,
        n_layers: 2,
        d_ff: 128,
    };
    let d = cfg.d_model;
    let v = cfg.vocab_size;

    let mut tok_emb = vec![0.0f32; v * d];
    let mut pos_emb = vec![0.0f32; cfg.max_ctx * d];
    for x in tok_emb.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.02;
    }
    for x in pos_emb.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.02;
    }

    let mut blocks = Vec::new();
    for _ in 0..cfg.n_layers {
        blocks.push(block(&mut rng, &cfg));
    }

    let mut ln_f_g = vec![1.0f32; d];
    let mut ln_f_b = vec![0.0f32; d];
    // small jitter
    for x in ln_f_g.iter_mut() {
        *x += (rng.gen::<f32>() - 0.5) * 0.01;
    }

    // lm_head [d x V]
    let mut lm_head = vec![0.0f32; d * v];
    for x in lm_head.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.02;
    }

    let w = GPTWeights {
        cfg,
        tok_emb,
        pos_emb,
        blocks,
        ln_f_g,
        ln_f_b,
        lm_head,
    };
    let weights_path = format!("{}/weights.json", args.out);
    fs::write(&weights_path, serde_json::to_vec(&w)?)?;

    // vocab: whitespace tokens; include <UNK> and <STOP>
    let mut id_to_tok = vec![
        "<UNK>".to_string(),
        "<STOP>".to_string(),
        "New".to_string(),
        "York".to_string(),
        "is".to_string(),
        "a".to_string(),
        "city".to_string(),
        "of".to_string(),
        "art".to_string(),
        ".".to_string(),
    ];
    // pad to vocab_size with deterministic tokens
    while id_to_tok.len() < v {
        id_to_tok.push(format!("tok{}", id_to_tok.len()));
    }
    let vocab = Vocab {
        id_to_tok,
        tok_to_id: Default::default(),
        unk: 0,
        stop: 1,
    };
    let vocab_path = format!("{}/vocab.json", args.out);
    fs::write(&vocab_path, serde_json::to_vec(&vocab)?)?;

    // default prompt
    let prompt_path = "examples/prompt.txt";
    if !Path::new(prompt_path).exists() {
        fs::create_dir_all("examples")?;
        fs::write(
            prompt_path,
            "New York is a city
",
        )?;
    }

    println!("wrote:");
    println!("  {}", weights_path);
    println!("  {}", vocab_path);
    Ok(())
}

fn block(rng: &mut StdRng, cfg: &GPTConfig) -> BlockWeights {
    let d = cfg.d_model;
    let dff = cfg.d_ff;

    let mut ln1_g = vec![1.0f32; d];
    let mut ln1_b = vec![0.0f32; d];
    let mut ln2_g = vec![1.0f32; d];
    let mut ln2_b = vec![0.0f32; d];

    for x in ln1_g.iter_mut() {
        *x += (rng.gen::<f32>() - 0.5) * 0.01;
    }
    for x in ln2_g.iter_mut() {
        *x += (rng.gen::<f32>() - 0.5) * 0.01;
    }

    let mut wq = vec![0.0f32; d * d];
    let mut wk = vec![0.0f32; d * d];
    let mut wv = vec![0.0f32; d * d];
    let mut wo = vec![0.0f32; d * d];
    let mut bq = vec![0.0f32; d];
    let mut bk = vec![0.0f32; d];
    let mut bv = vec![0.0f32; d];
    let mut bo = vec![0.0f32; d];

    for x in wq.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.02;
    }
    for x in wk.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.02;
    }
    for x in wv.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.02;
    }
    for x in wo.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.02;
    }
    for x in bq.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.01;
    }
    for x in bk.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.01;
    }
    for x in bv.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.01;
    }
    for x in bo.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.01;
    }

    let mut w1 = vec![0.0f32; d * dff];
    let mut b1 = vec![0.0f32; dff];
    let mut w2 = vec![0.0f32; dff * d];
    let mut b2 = vec![0.0f32; d];

    for x in w1.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.02;
    }
    for x in b1.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.01;
    }
    for x in w2.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.02;
    }
    for x in b2.iter_mut() {
        *x = (rng.gen::<f32>() - 0.5) * 0.01;
    }

    BlockWeights {
        ln1_g,
        ln1_b,
        wq,
        bq,
        wk,
        bk,
        wv,
        bv,
        wo,
        bo,
        ln2_g,
        ln2_b,
        w1,
        b1,
        w2,
        b2,
    }
}
