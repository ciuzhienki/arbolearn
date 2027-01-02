//! Measure planner work and stream deterministic evidence for the paired analysis.

mod observation;
mod policy;
#[allow(dead_code)]
pub mod rng;
mod score;
#[cfg(test)]
mod tests;

use observation::{BYTES, Bank, History, Ledger, Model};
use policy::{H, Table, Task};
use score::{Score, checked, forward};
use std::fmt::Write as _;
use std::hint::black_box;
use std::io::{self, Write as _};
use std::time::Instant;

#[derive(Default)]
struct Clock {
    models: usize,
    solves: usize,
    fixed: u128,
    free: u128,
    mix: u128,
    refresh: u128,
    finish: u128,
}

fn table(row: &mut String, policy: Table) {
    row.push(' ');
    for bits in policy.0 {
        write!(row, "{bits:06x}").unwrap();
    }
}

fn metrics(row: &mut String, z: Score) {
    for x in z.fields() {
        write!(row, " {x:.12}").unwrap();
    }
}

fn payment(row: &mut String, cap: usize, k: usize, bill: &Ledger, m: &Model) {
    assert_eq!(bill.paid, cap);
    write!(
        row,
        "P {cap} {k} {} {} {} {} {} .",
        bill.calibration, bill.express, bill.tail, bill.censored, bill.dropped
    )
    .unwrap();
    for j in &bill.trace {
        row.push(char::from(b'a' + j));
    }
    row.push(' ');
    for x in m.fall.into_iter().chain(m.lag) {
        write!(row, "{:016x}", x.to_bits()).unwrap();
    }
    row.push('\n');
}

struct Run<'a> {
    bank: &'a Bank,
    checkpoint: bool,
    audit: bool,
}

impl Run<'_> {
    fn compare(&self, row: &mut String, h: usize, model: &Model, clock: &mut Clock) {
        let task = Task {
            limit: h,
            checkpoint: self.checkpoint,
        };
        let start = Instant::now();
        let (mask, base) = black_box(task.fixed(black_box(model)));
        let first = Instant::now();
        let free = black_box(task.solve(black_box(model), 0., None));
        let second = Instant::now();
        let blend = black_box(task.constrained(black_box(model), base, free));
        let end = Instant::now();
        let refresh = black_box(task.refresh(black_box(model)));
        let refreshed = Instant::now();
        let finish = black_box(task.finish(black_box(model)));
        let done = Instant::now();
        clock.refresh += (refreshed - end).as_nanos();
        clock.finish += (done - refreshed).as_nanos();
        clock.fixed += (first - start).as_nanos();
        clock.free += (second - first).as_nanos();
        clock.mix += (end - second).as_nanos();
        clock.models += 1;
        clock.solves += blend.rounds;
        let v = blend.value();
        assert!(v.goal + 1e-8 >= base.value.goal && v.cost <= base.value.cost + 1e-8);
        assert!(v.cost + 1e-8 >= free.value.cost);
        assert!(score::certificate(
            task,
            model,
            base.policy,
            free.policy,
            &blend
        ));
        if self.audit {
            let literal = Table::literal(mask);
            for t in (0..=h).step_by(2) {
                for s in 0..5 {
                    if t >= policy::FAST[s] {
                        assert_eq!(base.policy.action(t, s), literal.action(t, s));
                    }
                }
            }
            assert!(forward(task, model, finish).goal + 1e-8 >= v.goal);
            for p in [base, free, blend.left, blend.right] {
                let fit = forward(task, model, p.policy);
                assert!(
                    (fit.reward() + p.value.cost).abs() < 1e-8
                        && (fit.goal - p.value.goal).abs() < 1e-8
                );
            }
        }
        // Only the frozen policies enter this block with the deployment law.
        let truth = self.bank.truth();
        let evaluate = |p| checked(task, truth, p, self.audit);
        let a = evaluate(base.policy);
        let b = evaluate(free.policy);
        let x = evaluate(blend.left.policy);
        let y = evaluate(blend.right.policy);
        let z = x.mix(y, blend.weight);
        write!(
            row,
            "R {h} {mask} {} {} {:.17} {:.17} {:.17} {:.17}",
            blend.rounds,
            u8::from(blend.failed),
            blend.weight,
            base.value.goal,
            free.value.goal,
            v.goal
        )
        .unwrap();
        table(row, free.policy);
        table(row, blend.left.policy);
        table(row, blend.right.policy);
        table(row, refresh);
        table(row, finish);
        write!(
            row,
            " {:.12} {:.12} {:.12} {:.12}",
            x.reward(),
            y.reward(),
            x.goal,
            y.goal
        )
        .unwrap();
        for q in [a, b, z, evaluate(refresh), evaluate(finish)] {
            metrics(row, q);
        }
        row.push('\n');
    }
}

fn panel(history: &History, data: &[u8], width: usize, lock: &[usize], audit: bool) {
    assert!(lock.is_empty() || lock.len() == 110);
    let mut clocks: [Clock; 3] = std::array::from_fn(|_| Clock::default());
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut text = String::new();
    writeln!(out, "H {}", history.ticks).unwrap();
    for (i, bytes) in data.as_chunks::<BYTES>().0.iter().enumerate() {
        let bank = Bank::read(bytes);
        let family = i / width % 2;
        let run = Run {
            bank: &bank,
            checkpoint: family == 1,
            audit,
        };
        let picked = |slot: usize| (family * 5 + slot) * 11;
        text.clear();
        writeln!(text, "T {i}").unwrap();
        for (slot, &h) in H.iter().enumerate() {
            let task = Task {
                limit: h,
                checkpoint: run.checkpoint,
            };
            for code in 0..32 {
                if !lock.is_empty() && lock[picked(slot)] != code {
                    continue;
                }
                let z = checked(task, bank.truth(), Table::literal(code), audit);
                write!(text, "L {h} {code}").unwrap();
                metrics(&mut text, z);
                text.push('\n');
            }
        }
        for (slot, cap) in [0, 200, 300].into_iter().enumerate() {
            for scheme in 0..if cap == 0 { 1 } else { 7 } {
                let needed = |deadline: usize| {
                    if lock.is_empty() || cap == 0 {
                        return true;
                    }
                    let begin = picked(deadline) + 1 + 5 * (slot - 1);
                    lock[begin..begin + 5].contains(&scheme)
                };
                if !(0..5).any(needed) {
                    continue;
                }
                let bill = bank.paid(cap, scheme);
                let model = history.fit(&bill);
                payment(&mut text, cap, scheme, &bill, &model);
                for (deadline, &h) in H.iter().enumerate() {
                    if needed(deadline) {
                        run.compare(&mut text, h, &model, &mut clocks[slot]);
                    }
                }
            }
        }
        out.write_all(text.as_bytes()).unwrap();
    }
    out.flush().unwrap();
    for c in clocks {
        eprintln!(
            "{} {} {} {} {} {} {}",
            c.models, c.solves, c.fixed, c.free, c.mix, c.refresh, c.finish
        );
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let width: usize = args[2].parse().unwrap();
    let n: usize = args[3].parse().unwrap();
    assert!(matches!(width, 3 | 4) && n * width * 2 < 1 << 18);
    if args[1] == "bank" {
        let seed: u64 = args[4].parse().unwrap();
        let mut content = Vec::with_capacity(n * width * 2 * BYTES);
        let mut ticks = 0;
        for i in 0..n * width * 2 {
            ticks += Bank::write(seed ^ i as u64, i % width, &mut content);
        }
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&args[5])
            .unwrap();
        file.write_all(&content).unwrap();
        println!("{ticks}");
        return;
    }
    assert!(matches!(args[1].as_str(), "audit" | "run"));
    let raw = std::fs::read(&args[4]).unwrap();
    assert_eq!(raw.len(), 128 * 6 * BYTES);
    let history = History::read(&raw);
    let input = std::fs::read(&args[5]).unwrap();
    assert_eq!(input.len(), n * width * 2 * BYTES);
    let picks = args[6]
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect::<Vec<_>>();
    panel(&history, &input, width, &picks, args[1] == "audit");
}
