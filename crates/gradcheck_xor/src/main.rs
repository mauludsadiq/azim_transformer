use clap::Parser;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value_t = 1e-4)]
    eps: f64,
    #[arg(long, default_value_t = 1)]
    steps: usize,
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn dsigmoid(a: f64) -> f64 {
    a * (1.0 - a)
}

fn mse_half(a2: &[f64], y: &[f64]) -> f64 {
    let n = a2.len() as f64;
    let mut s = 0.0;
    for i in 0..a2.len() {
        let d = a2[i] - y[i];
        s += d * d;
    }
    0.5 * (s / n)
}

fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        num += d * d;
        den += a[i] * a[i] + b[i] * b[i];
    }
    (num.sqrt()) / (den.sqrt() + 1e-12)
}

fn main() {
    let args = Args::parse();
    let mut rng = StdRng::seed_from_u64(args.seed);

    let x = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
    let y = [0.0, 1.0, 1.0, 0.0];

    // params: W1 [2x2], b1 [1x2], W2 [2x1], b2 [1x1]
    let mut w1 = vec![0.0f64; 4];
    let mut b1 = vec![0.0f64; 2];
    let mut w2 = vec![0.0f64; 2];
    let mut b2 = vec![0.0f64; 1];

    for v in w1.iter_mut() {
        *v = (rng.gen::<f64>() - 0.5) * 0.2;
    }
    for v in w2.iter_mut() {
        *v = (rng.gen::<f64>() - 0.5) * 0.2;
    }
    b2[0] = 0.0;

    for _ in 0..args.steps {
        let (a1, a2) = forward(&x, &w1, &b1, &w2, &b2);
        let l = mse_half(&a2, &y);
        println!("loss={:.6}", l);

        let (dw1, db1g, dw2, db2g) = backward(&x, &y, &a1, &a2, &w2);

        let eps = args.eps;
        let num_dw1 = numgrad_w1(&x, &y, &w1, &b1, &w2, &b2, eps);
        let num_db1 = numgrad_b1(&x, &y, &w1, &b1, &w2, &b2, eps);
        let num_dw2 = numgrad_w2(&x, &y, &w1, &b1, &w2, &b2, eps);
        let num_db2 = numgrad_b2(&x, &y, &w1, &b1, &w2, &b2, eps);

        println!("rel_err W1={:.3e}", rel_err(&dw1, &num_dw1));
        println!("rel_err b1={:.3e}", rel_err(&db1g, &num_db1));
        println!("rel_err W2={:.3e}", rel_err(&dw2, &num_dw2));
        println!("rel_err b2={:.3e}", rel_err(&db2g, &num_db2));
    }
}

fn forward(
    x: &[[f64; 2]; 4],
    w1: &[f64],
    b1: &[f64],
    w2: &[f64],
    b2: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut a1 = vec![0.0f64; 8];
    for i in 0..4 {
        for j in 0..2 {
            let mut s = 0.0;
            for k in 0..2 {
                s += x[i][k] * w1[k * 2 + j];
            }
            s += b1[j];
            a1[i * 2 + j] = sigmoid(s);
        }
    }

    let mut a2 = vec![0.0f64; 4];
    for i in 0..4 {
        let mut s = 0.0;
        for k in 0..2 {
            s += a1[i * 2 + k] * w2[k];
        }
        s += b2[0];
        a2[i] = sigmoid(s);
    }
    (a1, a2)
}

fn backward(
    x: &[[f64; 2]; 4],
    y: &[f64; 4],
    a1: &[f64],
    a2: &[f64],
    w2: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = 4.0f64;
    let mut delta2 = vec![0.0f64; 4];
    for i in 0..4 {
        delta2[i] = ((a2[i] - y[i]) / n) * dsigmoid(a2[i]);
    }

    let mut dw2 = vec![0.0f64; 2];
    for k in 0..2 {
        let mut s = 0.0;
        for i in 0..4 {
            s += a1[i * 2 + k] * delta2[i];
        }
        dw2[k] = s;
    }
    let db2 = vec![delta2.iter().sum::<f64>()];

    let mut delta1 = vec![0.0f64; 8];
    for i in 0..4 {
        for k in 0..2 {
            let back = delta2[i] * w2[k];
            delta1[i * 2 + k] = back * dsigmoid(a1[i * 2 + k]);
        }
    }

    let mut dw1 = vec![0.0f64; 4];
    for r in 0..2 {
        for c in 0..2 {
            let mut s = 0.0;
            for i in 0..4 {
                s += x[i][r] * delta1[i * 2 + c];
            }
            dw1[r * 2 + c] = s;
        }
    }

    let mut db1 = vec![0.0f64; 2];
    for c in 0..2 {
        let mut s = 0.0;
        for i in 0..4 {
            s += delta1[i * 2 + c];
        }
        db1[c] = s;
    }
    (dw1, db1, dw2, db2)
}

fn loss_from_params(
    x: &[[f64; 2]; 4],
    y: &[f64; 4],
    w1: &[f64],
    b1: &[f64],
    w2: &[f64],
    b2: &[f64],
) -> f64 {
    let (_a1, a2) = forward(x, w1, b1, w2, b2);
    mse_half(&a2, y)
}

fn numgrad_vec<F: Fn(&mut [f64]) -> f64>(p: &mut [f64], eps: f64, f: F) -> Vec<f64> {
    let mut g = vec![0.0f64; p.len()];
    for i in 0..p.len() {
        let old = p[i];
        p[i] = old + eps;
        let lp = f(p);
        p[i] = old - eps;
        let lm = f(p);
        p[i] = old;
        g[i] = (lp - lm) / (2.0 * eps);
    }
    g
}

fn numgrad_w1(
    x: &[[f64; 2]; 4],
    y: &[f64; 4],
    w1: &[f64],
    b1: &[f64],
    w2: &[f64],
    b2: &[f64],
    eps: f64,
) -> Vec<f64> {
    let mut p = w1.to_vec();
    numgrad_vec(&mut p, eps, |pp| loss_from_params(x, y, pp, b1, w2, b2))
}
fn numgrad_b1(
    x: &[[f64; 2]; 4],
    y: &[f64; 4],
    w1: &[f64],
    b1: &[f64],
    w2: &[f64],
    b2: &[f64],
    eps: f64,
) -> Vec<f64> {
    let mut p = b1.to_vec();
    numgrad_vec(&mut p, eps, |pp| loss_from_params(x, y, w1, pp, w2, b2))
}
fn numgrad_w2(
    x: &[[f64; 2]; 4],
    y: &[f64; 4],
    w1: &[f64],
    b1: &[f64],
    w2: &[f64],
    b2: &[f64],
    eps: f64,
) -> Vec<f64> {
    let mut p = w2.to_vec();
    numgrad_vec(&mut p, eps, |pp| loss_from_params(x, y, w1, b1, pp, b2))
}
fn numgrad_b2(
    x: &[[f64; 2]; 4],
    y: &[f64; 4],
    w1: &[f64],
    b1: &[f64],
    w2: &[f64],
    b2: &[f64],
    eps: f64,
) -> Vec<f64> {
    let mut p = b2.to_vec();
    numgrad_vec(&mut p, eps, |pp| loss_from_params(x, y, w1, b1, w2, pp))
}
