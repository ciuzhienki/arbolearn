//! The online selector sees only observed rewards, successor counts, and greedy policies on the training grid.
// usage: worker {dispatch|reserve} REPLAY INITIAL SHORT LONG {run|audit}

// Shared frozen modules include other objectives, recovery routines, and task definitions.
#[allow(dead_code)]
#[path = "../average.rs"]
mod average;
#[allow(dead_code)]
#[path = "../learn.rs"]
mod learn;
#[path = "../loss.rs"]
mod loss;
#[allow(dead_code)]
#[path = "../task.rs"]
mod task;

use average::{Average, Rule};
use learn::{Learner, Model, scores};
use std::hint::black_box;
use std::io::{self, Write};
use std::time::Instant;
use task::{GAMMA, TRAIN, Task};

const RULES: [Rule; 7] = [
    Rule::Uniform,
    Rule::Ema(0.25),
    Rule::Ema(0.5),
    Rule::Swa(2),
    Rule::Swa(3),
    Rule::Swa(5),
    Rule::Swa(7),
];
type Table = [(f64, u16); 90];

fn greedy<T: PartialOrd>(q: [T; 3]) -> u8 {
    (1..3).fold(0, |a, b| if q[b] > q[a] { b } else { a }) as u8
}

fn interpolate(q: &[f64; 90]) -> [u8; 24] {
    std::array::from_fn(|s| {
        greedy(std::array::from_fn(|a| {
            let j = 3 * s + a;
            (q[j] + q[j + 18]) * 0.5
        }))
    })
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

fn empirical(table: &Table, n: f64, actions: &[u8; TRAIN]) -> f64 {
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

fn choose(scores: &[f64; 7], fixed: usize) -> usize {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max - scores[fixed] <= 1e-10 {
        fixed
    } else {
        scores.iter().position(|v| max - v <= 1e-10).unwrap()
    }
}

fn main() -> io::Result<()> {
    let usage = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: worker {dispatch|reserve} REPLAY INITIAL SHORT LONG {run|audit}",
        )
    };
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [task, replay, initial, short, long, mode] = args.as_slice() else {
        return Err(usage());
    };
    let source = match task.as_str() {
        "dispatch" => Task::Dispatch,
        "reserve" => Task::Reserve,
        _ => return Err(usage()),
    };
    let parse = |x: &str| x.parse::<u64>().map_err(|_| usage());
    let fixed = [parse(short)?, parse(long)?];
    if fixed.iter().any(|&i| i >= 7) || !matches!(mode.as_str(), "run" | "audit") {
        return Err(usage());
    }
    let (seed, init) = (parse(replay)?, parse(initial)?);
    let audit = mode == "audit";
    let mut out = b"INT\x02".to_vec();
    out.extend(seed.to_le_bytes());
    out.extend(init.to_le_bytes());
    out.extend([source as u8, fixed[0] as u8, fixed[1] as u8, audit as u8]);
    let mut elapsed = [[0u128; 21]; 2];
    let mut draw = 0;
    let mut build = 0;
    let start = Instant::now();
    let mut fit = Learner::new(init, loss::LOSSES[0]);
    let mut training = start.elapsed().as_nanos();
    let mut table = [(0., 0u16); 90];
    let mut means = [336, 672].map(|_| RULES.map(|rule| Average::new(rule, 9)));
    let mut witness: [Vec<Model>; 2] = [Vec::new(), Vec::new()];
    for step in 1..=672 {
        let start = Instant::now();
        let batch = source.batch(seed, step - 1);
        draw += start.elapsed().as_nanos();
        let start = Instant::now();
        for ((sum, hits), sample) in table.iter_mut().zip(batch.iter().flatten()) {
            *sum += sample.reward;
            *hits += sample.next.map_or(0, |j| (j % 2) as u16);
        }
        build += start.elapsed().as_nanos();
        let start = Instant::now();
        fit.advance(&batch);
        training += start.elapsed().as_nanos();
        for (i, t) in [336, 672].into_iter().enumerate() {
            if step < t / 3 || step > t || step % (t / 12) != 0 {
                continue;
            }
            let timing = &mut elapsed[i];
            for (j, m) in means[i].iter_mut().enumerate() {
                let start = Instant::now();
                m.push(&fit.online, &[])?;
                timing[7 + j] += start.elapsed().as_nanos();
            }
            if audit {
                witness[i].push(fit.online);
            }
            if step != t {
                continue;
            }
            timing[..3].copy_from_slice(&[draw, training, build]);
            for (r, n) in table {
                out.extend(r.to_le_bytes());
                out.extend(n.to_le_bytes());
            }
            let models: [&Model; 7] = means[i]
                .each_ref()
                .map(|m| m.weights().unwrap().try_into().unwrap());
            let start = Instant::now();
            let policies = models.map(|w| std::array::from_fn(|s| greedy(scores(w, s))));
            let values = policies.each_ref().map(|p| empirical(&table, t as f64, p));
            let selected = choose(&values, fixed[i] as usize);
            timing[3] = start.elapsed().as_nanos();
            let start = Instant::now();
            let q = optimal(&table, t as f64);
            timing[4] = start.elapsed().as_nanos();
            let start = Instant::now();
            let actions = interpolate(&q);
            timing[5] = start.elapsed().as_nanos();
            out.push(selected as u8);
            for x in q {
                out.extend(x.to_le_bytes());
            }
            out.extend(actions);
            for j in 0..7 {
                out.extend(policies[j]);
                out.extend(values[j].to_le_bytes());
                let start = Instant::now();
                let predictions: [_; 24] = std::array::from_fn(|k| scores(models[j], k + 30));
                black_box(predictions.map(greedy));
                timing[14 + j] = start.elapsed().as_nanos();
                for z in predictions.into_iter().flatten() {
                    out.extend(z.to_le_bytes());
                }
            }
            timing[6] = timing[14 + selected];
            for w in witness[i].iter().flatten() {
                out.extend(w.to_le_bytes());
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
fn optimality_and_ties() {
    assert_eq!(greedy([1., 1., 0.]), 0);
    let mut edges = [0.; 90];
    edges[2] = 3.;
    edges[19] = 4.;
    assert_eq!(interpolate(&edges)[..3], [1, 0, 0]);
    let mut table = [(0., 1); 90];
    for (i, pair) in table.iter_mut().enumerate() {
        pair.0 = (i % 3) as f64;
    }
    let q = optimal(&table, 2.);
    assert!((q[2] - 1. - GAMMA - GAMMA * GAMMA).abs() < 1e-12);
    assert!(
        (empirical(&table, 2., &[2; 30]) - (3. + 2. * GAMMA + GAMMA * GAMMA) / 3.).abs() < 1e-12
    );
    assert_eq!(choose(&[0.; 7], 5), 5);
    assert_eq!(choose(&[0., 1., 1., 0., 0., 0., 0.], 3), 1);
}
