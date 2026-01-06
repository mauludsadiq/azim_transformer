use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[derive(Clone)]
pub struct DecodeCfg {
    pub temperature: f32, // <=0 => greedy
    pub top_k: usize,     // 0 disables
    pub top_p: f32,       // 1 disables
    pub max_new_tokens: usize,
    pub min_steps: usize, // mask stop until this many tokens generated
    pub no_repeat_window: usize,
}

pub fn softmax_temp(logits: &[f32], temp: f32) -> Vec<f32> {
    let t = if temp <= 0.0 { 1.0 } else { temp };
    let mut m = f32::NEG_INFINITY;
    for &v in logits {
        let z = v / t;
        if z > m {
            m = z;
        }
    }
    let mut exps = vec![0.0f32; logits.len()];
    let mut zsum = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        let e = ((v / t) - m).exp();
        exps[i] = e;
        zsum += e;
    }
    let inv = 1.0f32 / zsum;
    for e in exps.iter_mut() {
        *e *= inv;
    }
    exps
}

pub fn entropy(p: &[f32]) -> f32 {
    let mut h = 0.0f32;
    for &x in p {
        if x > 0.0 {
            h -= x * x.ln();
        }
    }
    h
}

pub fn top1_margin(logits: &[f32]) -> (usize, f32, f32) {
    let mut best = 0usize;
    let mut z1 = f32::NEG_INFINITY;
    let mut z2 = f32::NEG_INFINITY;
    for (i, &z) in logits.iter().enumerate() {
        if z > z1 {
            z2 = z1;
            z1 = z;
            best = i;
        } else if z > z2 {
            z2 = z;
        }
    }
    (best, z1, z1 - z2)
}

pub fn sample_categorical(p: &[(usize, f32)], rng: &mut StdRng) -> usize {
    let mut r = rng.gen::<f32>();
    let mut acc = 0.0f32;
    for &(id, w) in p {
        acc += w;
        if r <= acc {
            return id;
        }
    }
    p.last().unwrap().0
}

pub fn pick_next(
    logits: &[f32],
    cfg: &DecodeCfg,
    rng: &mut StdRng,
    stop_id: usize,
    step_generated: usize,
    recent: &[usize],
) -> usize {
    if cfg.temperature <= 0.0 {
        let mut best = 0usize;
        let mut zbest = f32::NEG_INFINITY;
        for (i, &z) in logits.iter().enumerate() {
            if step_generated < cfg.min_steps && i == stop_id {
                continue;
            }
            if cfg.no_repeat_window > 0 && recent.contains(&i) {
                continue;
            }
            if z > zbest {
                zbest = z;
                best = i;
            }
        }
        return best;
    }

    let mut p = softmax_temp(logits, cfg.temperature)
        .into_iter()
        .enumerate()
        .map(|(i, pr)| (i, pr))
        .collect::<Vec<_>>();

    // constraints
    p.retain(|(i, _)| !(step_generated < cfg.min_steps && *i == stop_id));
    if cfg.no_repeat_window > 0 {
        p.retain(|(i, _)| !recent.contains(i));
    }

    // top-k
    if cfg.top_k > 0 && cfg.top_k < p.len() {
        p.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        p.truncate(cfg.top_k);
    }

    // top-p
    if cfg.top_p < 1.0 {
        p.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let mut kept = vec![];
        let mut acc = 0.0f32;
        for (id, pr) in p {
            kept.push((id, pr));
            acc += pr;
            if acc >= cfg.top_p {
                break;
            }
        }
        p = kept;
    }

    // renorm
    let mut zsum = 0.0f32;
    for (_, pr) in p.iter() {
        zsum += *pr;
    }
    for (_, pr) in p.iter_mut() {
        *pr /= zsum;
    }

    // sample via CDF inversion
    sample_categorical(&p, rng)
}

pub fn rng_from_seed(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}
