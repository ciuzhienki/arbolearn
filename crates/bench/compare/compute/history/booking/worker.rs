//! Read one history at a time. The evaluator receives the law after prediction.
mod case;
mod net;
#[allow(dead_code)]
#[path = "../task.rs"]
mod source;
mod tables;
#[cfg(test)]
mod tests;

use case::{Frame, Law, Plan, STOPS, grade, position};
use std::{
    fmt::Write,
    hint::black_box,
    io::{self, BufRead},
    time::Instant,
};
use tables::{COMPLETE, GAP, supported};

pub struct Measurement {
    key: String,
    fit: u128,
    mean: usize,
    export: u128,
    clipped: usize,
    plan: Plan,
}

fn record(out: &mut String, metrics: &Measurement, truth: Option<(Law, &Plan)>) {
    let Measurement {
        key,
        fit,
        mean,
        export,
        clipped,
        plan,
    } = metrics;
    let clock = Instant::now();
    let decisions = black_box(black_box(plan).queries());
    let query = clock.elapsed().as_nanos();
    let tag = decisions
        .into_iter()
        .fold(0_u64, |bits, x| bits << 1 | u64::from(x));
    let (value, error) = truth.map_or((0., 0.), |(law, optimal)| grade(law, plan, optimal));
    write!(
        out,
        "P {key} {fit} {mean} {export} {query} {clipped} {tag} {value} {error} "
    )
    .unwrap();
    for x in &plan.data {
        assert!(x.is_finite());
        write!(out, "{:016x}", x.to_bits()).unwrap();
    }
    out.push('\n');
}

fn direct(name: u8, build: impl FnOnce() -> (Plan, usize)) -> Measurement {
    let clock = Instant::now();
    let (model, clipped) = build();
    black_box(&model);
    let time = clock.elapsed().as_nanos();
    let clock = Instant::now();
    let plan = black_box(model.clone());
    let export = clock.elapsed().as_nanos();
    Measurement {
        key: (name as char).to_string(),
        fit: time,
        mean: 0,
        export,
        clipped,
        plan,
    }
}

fn order<T>(items: &mut [T], history: usize) {
    items.rotate_left(history % items.len());
}

fn setting(text: &str) -> (usize, usize, u8) {
    let mut values = text.trim_start_matches('N').split('.');
    let code = values.next().unwrap().parse().unwrap();
    let n = values.next().unwrap().parse().unwrap();
    let mode = values.next().unwrap().as_bytes()[0];
    assert!(values.next().is_none() && matches!(n, 128 | 256) && b"LM".contains(&mode));
    (code, n, mode)
}

fn trial(line: &str) -> String {
    let mut out = String::new();
    let mut words = line.split_ascii_whitespace();
    let law = Law::name(words.next().unwrap());
    let id = words.next().unwrap().parse().unwrap();
    let seed = words.next().unwrap().parse().unwrap();
    let stream = words.next().unwrap().parse().unwrap();
    let phase = words.next().unwrap();
    assert!(matches!(phase, "development" | "screen"));
    let screen = phase == "screen";
    writeln!(out, "T {id} {seed} {stream}").unwrap();
    let optimal = screen.then(|| direct(b'O', || (tables::known(law), 0)));
    if let Some(o) = &optimal {
        record(&mut out, o, Some((law, &o.plan)));
    }
    let reference = optimal.as_ref().map(|m| (law, &m.plan));
    let mut bank = Vec::new();
    let mut total = 0;
    for n in STOPS {
        let now = Instant::now();
        for pass in bank.len()..n {
            bank.push(law.generate(stream, pass));
        }
        black_box(&bank);
        total += now.elapsed().as_nanos();
        let tag = bank.iter().flatten().fold(0_u64, |s, x| {
            s.wrapping_mul(0x100000001b3).wrapping_add(x.to_bits())
        });
        writeln!(out, "D {n} {total} {tag}").unwrap();
        let selected = screen.then(|| setting(words.next().unwrap()));
        let mut masks = if screen {
            vec![false, true]
        } else {
            vec![false]
        };
        order(&mut masks, id);
        for gap in masks {
            let now = Instant::now();
            let rows = buffer(&bank, gap);
            black_box(&rows);
            writeln!(out, "A {} {}", u8::from(gap), now.elapsed().as_nanos()).unwrap();
            if let Some((code, stop, read)) = selected {
                let mut codes = if gap { GAP } else { COMPLETE }.as_bytes().to_vec();
                codes.push(b'N');
                order(&mut codes, id);
                for name in codes {
                    let m = if name == b'N' {
                        net::fit(&rows, seed, gap, code, Some((stop, read)))
                            .pop()
                            .unwrap()
                    } else {
                        direct(name, || tables::fit(name, gap, &rows))
                    };
                    record(&mut out, &m, reference);
                }
            } else {
                let mut codes = (0..net::CODES).collect::<Vec<_>>();
                order(&mut codes, id);
                for code in codes {
                    for m in net::fit(&rows, seed, false, code, None) {
                        record(&mut out, &m, None);
                    }
                }
            }
        }
    }
    assert!(words.next().is_none());
    out
}

fn buffer(bank: &[Frame], gap: bool) -> Vec<Frame> {
    bank.iter()
        .map(|frame| {
            std::array::from_fn(|k| {
                if supported(position(k).1, gap) {
                    frame[k]
                } else {
                    f64::NAN
                }
            })
        })
        .collect()
}

fn main() {
    for line in io::stdin().lock().lines() {
        print!("{}", trial(&line.unwrap()));
    }
}
