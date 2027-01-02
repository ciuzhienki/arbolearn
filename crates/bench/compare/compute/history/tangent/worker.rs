//! One CPU process for a task. All machines receive the same recipes and stream keys.
mod model;
mod optimizer;
mod tape;
#[allow(dead_code)]
#[path = "../task.rs"]
mod task;
#[cfg(test)]
mod tests;

use model::{DEEP, Point, SHALLOW, Weights, initial};
use optimizer::{ADAM, CELLS, Fit, UM, split};
use std::{
    array,
    fmt::Write,
    hint::black_box,
    io::{self, BufRead},
    time::Instant,
};
use tape::{Order, Predictions, Tape};
use task::Task;

fn forecasts(out: &mut String, y: &Predictions) {
    for v in y.iter().flatten() {
        assert!(v.is_finite());
        write!(out, "{:016x}", v.to_bits()).unwrap();
    }
    out.push('\n');
}

fn query<const N: usize>(out: &mut String, m: &Weights<N>, read: &str, t: usize, export: u128) {
    let begin = Instant::now();
    let values: Predictions = array::from_fn(|i| Point::new(black_box(m), i).q);
    black_box(&values);
    write!(out, "Q {t} {read} {export} {} ", begin.elapsed().as_nanos()).unwrap();
    forecasts(out, &values)
}

fn parse(s: &str) -> Vec<usize> {
    s.split(',').map(|v| v.parse().unwrap()).collect()
}

fn run<const N: usize>(out: &mut String, tape: &Tape, seed: u64, design: &str, spec: &str) {
    let (modes, dates) = spec.split_once('@').unwrap();
    let dates = parse(dates);
    let clock = Instant::now();
    let start = initial::<N>(seed);
    black_box(&start);
    writeln!(out, "D {design} {}", clock.elapsed().as_nanos()).unwrap();
    let all: Order = array::from_fn(|i| i);
    let small = design == "small";
    for code in parse(modes) {
        let time = Instant::now();
        let mut fit = Fit::new(start, code);
        let init = time.elapsed().as_nanos();
        writeln!(out, "M {code} {init}").unwrap();
        let (mut train, mut means) = (0, 0);
        let mut zero = 0;
        let mut denied = 0;
        let mut peak = 0.0_f64;
        for (i, frame) in tape.frames.iter().enumerate() {
            let t = i + 1;
            let check = code == UM && design == "main" && (t == 96 || t == 768);
            let snapshot = if check { Some(fit.m) } else { None };
            let rows = if small { &frame.order } else { &all };
            for group in rows.chunks_exact(if small { 15 } else { CELLS }) {
                let begin = Instant::now();
                let (r, blocked) = fit.advance(&frame.batch, group);
                train += begin.elapsed().as_nanos();
                denied += usize::from(blocked);
                zero += usize::from(r == 0.);
                peak = peak.max(r);
                let begin = Instant::now();
                fit.add();
                means += begin.elapsed().as_nanos();
            }
            if let Some(m) = snapshot {
                let start = Instant::now();
                let z = split(&m, &frame.batch, &all, &frame.order);
                write!(out, "V {t} {}", start.elapsed().as_nanos()).unwrap();
                for value in z {
                    write!(out, " {value}").unwrap();
                }
                out.push('\n');
            }
            if (design == "main" && t % 6 == 0) || dates.contains(&t) {
                writeln!(out, "C {t} {train} {means} {zero} {peak} {denied}").unwrap();
            }
            if dates.contains(&t) {
                if code == UM || code >= ADAM {
                    query(out, &fit.m, "L", t, 0);
                }
                let start = Instant::now();
                let avg = fit.mean();
                black_box(&avg);
                query(out, &avg, "M", t, start.elapsed().as_nanos());
            }
        }
        black_box(&fit);
    }
}

fn trial(line: &str) -> String {
    let mut fields = line.split_ascii_whitespace();
    let task = match fields.next().unwrap() {
        "dispatch" => Task::Dispatch,
        "reserve" => Task::Reserve,
        _ => panic!("unknown law"),
    };
    let seed = fields.next().unwrap().parse().unwrap();
    let replay = fields.next().unwrap().parse().unwrap();
    let layout = fields.next().unwrap().parse().unwrap();
    let tape = Tape::build(task, replay, layout);
    let mut out = String::new();
    write!(out, "T {}", tape.hash).unwrap();
    for value in tape.draw.iter().chain(&tape.shuffle) {
        write!(out, " {value}").unwrap();
    }
    out.push('\n');
    for (epoch, count, solve, q_time, predictions) in tape::plan(&tape) {
        write!(out, "P {epoch} {count} {solve} {q_time} ").unwrap();
        forecasts(&mut out, &predictions);
    }
    for item in fields {
        let (name, spec) = item.split_once(':').unwrap();
        match name {
            "main" | "small" => run::<SHALLOW>(&mut out, &tape, seed, name, spec),
            "deep" => run::<DEEP>(&mut out, &tape, seed, name, spec),
            _ => panic!("unknown design"),
        }
    }
    out
}

fn main() {
    for line in io::stdin().lock().lines() {
        print!("{}", trial(&line.unwrap()));
    }
}
