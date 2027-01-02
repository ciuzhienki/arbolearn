//! Single-task measurement. The caller checks all counters against an independent sampler.
#[allow(dead_code)]
#[path = "../tangent/model.rs"]
mod model;
#[allow(dead_code)]
#[path = "../tangent/optimizer.rs"]
mod optimizer;
#[allow(dead_code)]
#[path = "../task.rs"]
mod source;
mod task;
#[cfg(test)]
mod tests;

use model::{Point, SHALLOW, Weights, initial};
use optimizer::{Batch, Fit};
use std::{
    array,
    fmt::Write,
    hint::black_box,
    io::{self, BufRead},
    time::Instant,
};
use task::{DATES, GAMMA, ROWS, Row, TRAIN, sample, tickets};

type Forecast = [Row; TRAIN];
fn write_scores(out: &mut String, scores: &Forecast) {
    for x in scores.iter().flatten() {
        assert!(x.is_finite());
        write!(out, "{:016x}", x.to_bits()).unwrap();
    }
    out.push('\n');
}

#[derive(Clone, Copy, Default)]
struct Cell {
    pay: f64,
    visits: [u32; 8],
}

fn planning(out: &mut String, frames: &[Batch]) {
    let start = Instant::now();
    let mut model = [[Cell::default(); 3]; TRAIN];
    let mut time = start.elapsed().as_nanos();
    let mut first = 0;
    for end in DATES {
        let clock = Instant::now();
        for frame in &frames[first..end] {
            for i in 0..TRAIN {
                for (a, r) in frame[i].iter().enumerate() {
                    model[i][a].pay += r.reward;
                    if let Some(y) = r.next {
                        assert_eq!(y / 8, i / 8 + 1);
                        model[i][a].visits[y % 8] += 1;
                    }
                }
            }
        }
        time += clock.elapsed().as_nanos();
        first = end;
        let clock = Instant::now();
        let mut values = [0.; TRAIN + 8];
        let mut q = [[0.; 3]; TRAIN];
        for i in (0..TRAIN).rev() {
            for a in 0..3 {
                let v = model[i][a];
                let mut reward = v.pay;
                for (k, n) in v.visits.iter().enumerate() {
                    reward += GAMMA * (*n as f64) * values[8 * (i / 8 + 1) + k];
                }
                q[i][a] = reward / end as f64;
            }
            values[i] = q[i][0].max(q[i][1]).max(q[i][2]);
        }
        black_box(&q);
        let solve = clock.elapsed().as_nanos();
        let clock = Instant::now();
        let scores: Forecast = array::from_fn(|i| black_box(&q)[i]);
        black_box(&scores);
        write!(
            out,
            "P {end} {time} {solve} {} ",
            clock.elapsed().as_nanos()
        )
        .unwrap();
        write_scores(out, &scores);
    }
}

fn forecast(out: &mut String, w: &Weights<SHALLOW>, t: usize, label: char, export: u128) {
    let now = Instant::now();
    let q = array::from_fn(|i| Point::new(black_box(w), i).q);
    black_box(&q);
    write!(out, "Q {t} {label} {export} {} ", now.elapsed().as_nanos()).unwrap();
    write_scores(out, &q);
}

fn train(out: &mut String, rows: &[Batch], m: Weights<SHALLOW>, code: usize) {
    let ids: [usize; ROWS] = array::from_fn(|i| i);
    let clock = Instant::now();
    let mut fit = Fit::new(m, code);
    writeln!(out, "M {code} {}", clock.elapsed().as_nanos()).unwrap();
    let (mut update, mut mean) = (0, 0);
    for (i, batch) in rows.iter().enumerate() {
        let clock = Instant::now();
        fit.advance(batch, &ids);
        update += clock.elapsed().as_nanos();
        let clock = Instant::now();
        fit.add();
        mean += clock.elapsed().as_nanos();
        let t = i + 1;
        if DATES.contains(&t) {
            writeln!(out, "C {t} {update} {mean}").unwrap();
            forecast(out, &fit.m, t, 'L', 0);
            let now = Instant::now();
            let v = black_box(fit.mean());
            forecast(out, &v, t, 'M', now.elapsed().as_nanos());
        }
    }
}

fn trial(line: &str) -> String {
    let mut out = String::new();
    let mut specs = line.split_ascii_whitespace();
    let clinic = match specs.next().unwrap() {
        "shop" => false,
        "clinic" => true,
        _ => panic!("unknown task"),
    };
    let seed = specs.next().unwrap().parse().unwrap();
    let key = specs.next().unwrap().parse().unwrap();
    let anchor = specs.next().unwrap().parse().unwrap();
    let now = Instant::now();
    let w = initial::<SHALLOW>(seed);
    black_box(&w);
    writeln!(out, "T {seed} {key} {anchor} {}", now.elapsed().as_nanos()).unwrap();
    for run in specs {
        let (name, numbers) = run.split_once(':').unwrap();
        let now = Instant::now();
        let mut tape = Vec::with_capacity(task::STEPS);
        let mut clocks = [now.elapsed().as_nanos(), 0];
        let mut tag = 0_u64;
        writeln!(out, "A {name}").unwrap();
        for b in 0..task::STEPS / task::BLOCK {
            let now = Instant::now();
            let data = tickets(key, anchor, name.as_bytes()[0], b);
            black_box(&data);
            clocks[0] += now.elapsed().as_nanos();
            let now = Instant::now();
            for x in &data {
                tape.push(sample(clinic, x));
            }
            black_box(&tape);
            clocks[1] += now.elapsed().as_nanos();
            tag = data.iter().flatten().flatten().fold(tag, |s, t| {
                s.wrapping_mul(0x100000001b3).wrapping_add(*t as u64)
            });
            if DATES.contains(&tape.len()) {
                writeln!(out, "V {} {} {} {tag}", tape.len(), clocks[0], clocks[1]).unwrap();
            }
        }
        planning(&mut out, &tape);
        for number in numbers.split(',') {
            let code = number.parse().unwrap();
            assert!((3..19).contains(&code));
            train(&mut out, &tape, w, code);
        }
    }
    out
}

fn main() {
    for row in io::stdin().lock().lines() {
        print!("{}", trial(&row.unwrap()));
    }
}
