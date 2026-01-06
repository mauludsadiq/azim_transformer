use anyhow::Result;
use clap::Parser;
use std::fs;
use transformer::decode::{
    entropy, pick_next, rng_from_seed, softmax_temp, top1_margin, DecodeCfg,
};
use transformer::model::{GPTWeights, GPT};
use transformer::trace::{write_run_lock, StepTrace, TraceWriters};
use transformer::vocab::Vocab;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "artifacts")]
    assets: String,
    #[arg(long, default_value = "examples/prompt.txt")]
    prompt: String,
    #[arg(long, default_value = "artifacts/out")]
    out: String,

    #[arg(long, default_value_t = 7)]
    seed: u64,
    #[arg(long, default_value_t = 40)]
    max_new: usize,

    #[arg(long, default_value_t = 0.9)]
    temp: f32,
    #[arg(long, default_value_t = 20)]
    top_k: usize,
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,
    #[arg(long, default_value_t = 8)]
    min_steps: usize,
    #[arg(long, default_value_t = 6)]
    no_repeat: usize,

    #[arg(long, default_value_t = 10)]
    topk_log: usize,
}

fn topk_pairs(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut v: Vec<(usize, f32)> = logits.iter().cloned().enumerate().collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    v.truncate(k.min(v.len()));
    v
}

fn main() -> Result<()> {
    let args = Args::parse();
    fs::create_dir_all(&args.out)?;

    let weights_path = format!("{}/weights.json", args.assets);
    let vocab_path = format!("{}/vocab.json", args.assets);

    let w = GPTWeights::from_json(&weights_path)?;
    let gpt = GPT::new(w);
    let vocab = Vocab::from_json_file(&vocab_path)?;

    let prompt_txt = fs::read_to_string(&args.prompt)?;
    let mut ids = vocab.encode_whitespace(&prompt_txt);
    if ids.is_empty() {
        ids.push(vocab.unk);
    }

    let decode = DecodeCfg {
        temperature: args.temp,
        top_k: args.top_k,
        top_p: args.top_p,
        max_new_tokens: args.max_new,
        min_steps: args.min_steps,
        no_repeat_window: args.no_repeat,
    };

    let mut rng = rng_from_seed(args.seed);
    let mut writers = TraceWriters::new(&args.out)?;

    let mut generated: Vec<usize> = vec![];
    for step in 0..decode.max_new_tokens {
        let logits = gpt.forward_logits_last(&ids)?;
        let p = softmax_temp(&logits, decode.temperature.max(1e-6));
        let h = entropy(&p);
        let (argmax, _z1, margin) = top1_margin(&logits);
        let top1_prob = p[argmax];

        let recent = if decode.no_repeat_window == 0 {
            vec![]
        } else {
            let start = generated.len().saturating_sub(decode.no_repeat_window);
            generated[start..].to_vec()
        };

        let pick = pick_next(&logits, &decode, &mut rng, vocab.stop, step, &recent);

        let tr = StepTrace {
            step,
            topk: topk_pairs(&logits, args.topk_log),
            pick,
            entropy: h,
            top1_prob,
            margin,
        };
        writers.write_step(&tr)?;

        ids.push(pick);
        generated.push(pick);

        if pick == vocab.stop && step >= decode.min_steps {
            break;
        }
    }

    writers.flush()?;

    let out_text = vocab.decode_whitespace(&ids);
    let out_path = format!("{}/output.txt", args.out);
    fs::write(&out_path, out_text)?;

    let decode_json = serde_json::json!({
        "temperature": decode.temperature,
        "top_k": decode.top_k,
        "top_p": decode.top_p,
        "max_new_tokens": decode.max_new_tokens,
        "min_steps": decode.min_steps,
        "no_repeat_window": decode.no_repeat_window
    });

    let cid = write_run_lock(
        &args.out,
        args.seed,
        decode_json,
        &args.prompt,
        &weights_path,
        &vocab_path,
        &out_path,
    )?;
    println!("run_lock_cid={}", cid);
    println!("output={}", out_path);
    Ok(())
}
