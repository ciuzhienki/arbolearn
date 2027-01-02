//! One CPU fit at two nested budgets. Only blind jobs may produce held-out predictions.
// usage: worker REPLAY INITIAL LAYOUT TARGET BLIND WITNESS SHORT LONG

#[allow(dead_code)]
#[path = "../average.rs"]
mod average;
#[allow(dead_code)]
#[path = "../learn.rs"]
mod learn;
#[path = "../loss.rs"]
mod loss;
mod task;

use average::{Average, Rule};
use learn::{Learner, Model, scores};
use std::hint::black_box;
use std::io::{self, Write};
use std::time::Instant;
use task::{ANCHORS, GAMMA, TEST, TRAIN, midpoint};

type Table = [(f64, u16); 90];
const RULES: [Rule; 7] = [
    Rule::Uniform,
    Rule::Ema(0.25),
    Rule::Ema(0.5),
    Rule::Swa(2),
    Rule::Swa(3),
    Rule::Swa(5),
    Rule::Swa(7),
];

fn timed<R>(ns: &mut u128, f: impl FnOnce() -> R) -> R {
    let start = Instant::now();
    let value = f();
    *ns += start.elapsed().as_nanos();
    value
}

fn greedy<T: PartialOrd>(q: [T; 3]) -> u8 {
    (1..3).fold(0, |a, b| if q[b] > q[a] { b } else { a }) as u8
}

fn backup(table: &Table, n: f64, k: usize, v: &[f64; TRAIN]) -> f64 {
    let (sum, hits) = table[k];
    if k % 18 >= 12 {
        return sum / n;
    }
    let j = k / 6 * 2 + 2;
    let high = f64::from(hits);
    (sum + GAMMA * ((n - high) * v[j] + high * v[j + 1])) / n
}

fn estimate(table: &Table, n: f64, actions: &[u8; TRAIN]) -> f64 {
    let mut v = [0.; TRAIN];
    for i in (0..TRAIN).rev() {
        v[i] = backup(table, n, 3 * i + actions[i] as usize, &v);
    }
    v.iter().sum::<f64>() / TRAIN as f64
}

fn optimal(table: &Table, n: f64) -> [f64; 90] {
    let mut v = [f64::NEG_INFINITY; TRAIN];
    let mut q = [0.; 90];
    for i in (0..90).rev() {
        q[i] = backup(table, n, i, &v);
        v[i / 3] = v[i / 3].max(q[i]);
    }
    q
}

// Use an orthogonal basis for the three monomials before projecting the 18 response vectors.
fn regress(x: [f64; 5], q: &[f64; 90]) -> [[f64; 3]; 18] {
    let dot = |a: [f64; 5], b: [f64; 5]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mean = dot(x, [1.; 5]) / 5.;
    let second = dot(x, x) / 5.;
    let linear = x.map(|u| u - mean);
    let slope = dot(linear, x.map(|u| u * u)) / dot(linear, linear);
    let square = x.map(|u| u * u - second - slope * (u - mean));
    std::array::from_fn(|j| {
        let y = std::array::from_fn(|i| q[i * 18 + j]);
        let a = dot(y, square) / dot(square, square);
        let b = dot(y, linear) / dot(linear, linear) - a * slope;
        [dot(y, [1.; 5]) / 5. - b * mean - a * second, b, a]
    })
}

fn predict(score: impl Fn(f64, usize) -> f64) -> [[f64; 3]; TEST] {
    let q = std::array::from_fn(|s| std::array::from_fn(|a| score(midpoint(s), 3 * (s % 6) + a)));
    black_box(q.map(greedy));
    q
}

fn main() -> io::Result<()> {
    let args = std::env::args()
        .skip(1)
        .map(|a| a.parse().unwrap())
        .collect::<Vec<u64>>();
    let &[seed, initial, layout, target, blind, audit, short, long] = args.as_slice() else {
        panic!("expected eight arguments");
    };
    assert!(target <= blind && blind <= 1 && audit <= 1 && short < 7 && long < 7);
    let xs = task::support(layout);
    ANCHORS.set(xs).unwrap();
    let mut out = b"REG\x01".to_vec();
    for arg in args {
        out.extend(arg.to_le_bytes());
    }
    let mut sample = 0;
    let mut build = 0;
    let mut train = 0;
    let mut fit = timed(&mut train, || Learner::new(initial, loss::LOSSES[0]));
    let mut table = [(0., 0u16); 90];
    let mut means = [short, long].map(|_| RULES.map(|r| Average::new(r, 9)));
    let mut witness: [Vec<Model>; 2] = [Vec::new(), Vec::new()];
    let mut elapsed = [[0u128; 23]; 2];
    for step in 1..=672 {
        let batch = timed(&mut sample, || task::batch(target == 1, seed, step - 1));
        timed(&mut build, || {
            for ((sum, hits), row) in table.iter_mut().zip(batch.iter().flatten()) {
                *sum += row.reward;
                *hits += row.next.map_or(0, |j| (j % 2) as u16);
            }
        });
        timed(&mut train, || fit.advance(&batch));
        for (i, t) in [336, 672].into_iter().enumerate() {
            if step < t / 3 || step > t || step % (t / 12) != 0 {
                continue;
            }
            let ns = &mut elapsed[i];
            for (j, mean) in means[i].iter_mut().enumerate() {
                timed(&mut ns[9 + j], || mean.push(&fit.online, &[]))?;
            }
            if audit == 1 {
                witness[i].push(fit.online);
            }
            if step != t {
                continue;
            }
            ns[..3].copy_from_slice(&[sample, train, build]);
            let models: [&Model; 7] = means[i]
                .each_ref()
                .map(|m| m.weights().unwrap().try_into().unwrap());
            let mut ties = [0u8; 7];
            let (policies, values, selected) = timed(&mut ns[3], || {
                let policies: [[u8; TRAIN]; 7] = std::array::from_fn(|j| {
                    std::array::from_fn(|s| {
                        let q = scores(models[j], s);
                        let a = greedy(q);
                        ties[j] += u8::from(q.iter().filter(|&&x| x == q[a as usize]).count() > 1);
                        a
                    })
                });
                let values = policies.each_ref().map(|p| estimate(&table, t as f64, p));
                let best = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let fixed = [short, long][i] as usize;
                let chosen = if best - values[fixed] <= 1e-10 {
                    fixed
                } else {
                    values.iter().position(|x| best - x <= 1e-10).unwrap()
                };
                (policies, values, chosen)
            });
            for (r, h) in table {
                out.extend(r.to_le_bytes());
                out.extend(h.to_le_bytes());
            }
            out.push(selected as u8);
            let mut predictions = [[[0_f32; 3]; TEST]; 7];
            if blind == 1 {
                for k in 0..7 {
                    let j = (k + ((layout >> 1) % 7) as usize) % 7;
                    predictions[j] = timed(&mut ns[16 + j], || {
                        let q = std::array::from_fn(|s| scores(models[j], s + TRAIN));
                        black_box(q.map(greedy));
                        q
                    });
                }
            }
            for j in 0..7 {
                out.extend(policies[j]);
                out.extend(values[j].to_le_bytes());
                out.push(ties[j]);
                if blind == 1 {
                    for v in predictions[j].into_iter().flatten() {
                        out.extend(v.to_le_bytes());
                    }
                }
            }
            if blind == 1 {
                ns[8] = ns[16 + selected];
                let q = timed(&mut ns[4], || optimal(&table, t as f64));
                let poly = timed(&mut ns[5], || regress(xs, &q));
                let local = timed(&mut ns[6], || {
                    let start = xs.iter().position(|&x| x == 0.25).unwrap() * 18;
                    predict(|x, j| {
                        let w = 2. * (x - 0.25);
                        (1. - w) * q[start + j] + w * q[start + 18 + j]
                    })
                });
                let quadratic = timed(&mut ns[7], || {
                    predict(|x, j| {
                        let [c, b, a] = poly[j];
                        c + x * (b + a * x)
                    })
                });
                for z in local.into_iter().chain(quadratic).flatten() {
                    out.extend(z.to_le_bytes());
                }
            }
            for x in witness[i].iter().flatten() {
                out.extend(x.to_le_bytes());
            }
        }
    }
    eprintln!("{}", size_of::<Table>());
    for ns in elapsed.into_iter().flatten() {
        eprintln!("{ns}");
    }
    io::stdout().lock().write_all(&out)
}

#[test]
fn both_supports_reproduce_quadratics() {
    for side in [0, 1] {
        let x = task::support(side);
        let q = std::array::from_fn(|i| 3. * x[i / 18].powi(2) - x[i / 18] + (i % 18) as f64);
        for (i, [c, b, a]) in regress(x, &q).iter().copied().enumerate() {
            assert!(
                (c - i as f64).abs() < 1e-12 && (b + 1.).abs() < 1e-12 && (a - 3.).abs() < 1e-12
            );
        }
    }
}
