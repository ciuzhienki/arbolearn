//! A private CPU reference worker. Input contains explicit stream keys and readout dates.
#[allow(dead_code)]
#[path = "../learn.rs"]
mod learn;
#[allow(dead_code)]
#[path = "../loss.rs"]
mod loss;
mod network;
#[allow(dead_code)]
#[path = "../task.rs"]
mod task;
#[cfg(test)]
mod tests;

use crate::learn::{Model, PARAMS};
use crate::network::{Fit, Pair, Report, scores};
use crate::task::Task;
use std::hint::black_box;
use std::io::{self, BufRead};
use std::time::Instant;
use std::{array, fmt::Write};

const STEPS: usize = 192;
const WIDTH: usize = 12;
const BLOCKS: usize = STEPS / WIDTH;

fn tape(task: Task, keys: [u64; 2]) -> (Vec<Pair>, [u128; BLOCKS], u64) {
    let mut pairs = Vec::with_capacity(STEPS);
    let mut times = [0; BLOCKS];
    for (block, time) in times.iter_mut().enumerate() {
        let start = Instant::now();
        for offset in 0..WIDTH {
            pairs.push(keys.map(|s| task.batch(s, block * WIDTH + offset)));
        }
        *time = start.elapsed().as_nanos();
    }
    let mut fingerprint = 0u64;
    for sample in pairs.iter().flatten().flatten().flatten() {
        for word in [sample.reward.to_bits(), sample.next.unwrap_or(31) as u64] {
            fingerprint = fingerprint.wrapping_mul(0x100000001b3).wrapping_add(word);
        }
    }
    (pairs, times, fingerprint)
}

fn query(output: &mut String, m: &Model, label: &str, t: usize, code: usize) {
    let now = Instant::now();
    let y: [_; 54] = array::from_fn(|i| scores(black_box(m), i));
    black_box(&y);
    let time = now.elapsed().as_nanos();
    write!(output, "Q {code} {t} {label} {time} ").unwrap();
    for x in y.into_iter().flatten() {
        assert!(x.is_finite());
        write!(output, "{:016x}", x.to_bits()).unwrap();
    }
    output.push('\n');
}

fn fit(
    output: &mut String,
    start: Model,
    code: usize,
    fraction: f64,
    dates: &[usize],
    pairs: &[Pair],
) {
    let launch = Instant::now();
    let mut learner = Fit::new(start, code, fraction);
    let init = launch.elapsed().as_nanos();
    let mut trace = [Report::default(); STEPS];
    let mut sums = [0.; PARAMS];
    let mut clocks = Vec::new();
    let average = code < 18;
    for block in 0..BLOCKS {
        let mut updates = 0;
        let mut means = 0;
        let end = (block + 1) * WIDTH;
        for i in block * WIDTH..end {
            let now = Instant::now();
            trace[i] = learner.step(&pairs[i], i + 1);
            updates += now.elapsed().as_nanos();
            if average {
                let now = Instant::now();
                for (s, z) in sums.iter_mut().zip(&learner.m) {
                    *s += z;
                }
                means += now.elapsed().as_nanos();
            }
        }
        clocks.push((updates, means));
        if dates.contains(&end) {
            query(output, &learner.m, "L", end, code);
            if average {
                let mean = sums.map(|s| s / end as f64);
                query(output, &mean, "M", end, code);
            }
        }
    }
    write!(output, "C {code} {init}").unwrap();
    for (u, a) in clocks {
        write!(output, " {u} {a}").unwrap();
    }
    output.push('\n');
    if !(2..18).contains(&code) {
        for r in trace {
            writeln!(
                output,
                "B {} {} {} {} {}",
                r.signal, r.norm2, r.curvature, r.rate, r.anomaly as u8
            )
            .unwrap();
        }
    }
}

fn parse(word: &str) -> Vec<usize> {
    word.split(',').map(|v| v.parse().unwrap()).collect()
}

fn main() {
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut fields = line.split_ascii_whitespace();
        let task = match fields.next().unwrap() {
            "dispatch" => Task::Dispatch,
            "reserve" => Task::Reserve,
            _ => panic!("invalid task"),
        };
        let seed = fields.next().unwrap().parse().unwrap();
        let keys = array::from_fn(|_| fields.next().unwrap().parse().unwrap());
        let codes = parse(fields.next().unwrap());
        let fraction = fields.next().unwrap().parse().unwrap();
        let dates = parse(fields.next().unwrap());
        assert!(fields.next().is_none());
        let mut output = String::new();
        let (pairs, times, fingerprint) = tape(task, keys);
        let begin = Instant::now();
        let initial = learn::Learner::new(seed, loss::Loss::Huber).online;
        let shared = begin.elapsed().as_nanos();
        write!(output, "H {fingerprint} {shared}").unwrap();
        for value in times {
            write!(output, " {value}").unwrap();
        }
        output.push('\n');
        for code in codes {
            fit(&mut output, initial, code, fraction, &dates, &pairs);
        }
        print!("{output}");
    }
}
