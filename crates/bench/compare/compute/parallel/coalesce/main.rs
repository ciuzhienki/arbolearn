//! Benchmark exact scenario reuse and the separate finite reference.

mod exact;
#[path = "../storage/inputs.rs"]
pub mod inputs;
mod roll;
#[path = "../storage/world.rs"]
pub mod world;

use inputs::{Dice, Tape};
use roll::{CAP, Decision, Groups, METHODS, Query, Row, run, verify};
use std::{
    hint::black_box,
    io::{self, BufRead, Write},
    mem::size_of,
    time::Instant,
};
use world::{State, World};

const ROUNDS: usize = 5;

fn compare(q: Query, rate: u16, mapped: bool, key: u64, order: u64, out: &mut impl Write) {
    let mut traces: [Vec<Row>; 5] = std::array::from_fn(|_| Vec::with_capacity(q.width));
    let checked: [Decision; 5] = std::array::from_fn(|i| {
        let mut world = World::new(rate, mapped, key);
        let row = run::<true>(i, &mut world, q, &mut traces[i]);
        assert_eq!(world.calls, row.totals.groups.iter().sum::<usize>());
        row
    });
    for k in 1..5 {
        verify(&traces[0], &traces[k], k >= 3);
        assert_eq!(checked[0].action, checked[k].action);
    }
    assert_eq!(checked[1], checked[2]);
    assert_eq!(checked[3], checked[4]);
    let mut times = [[0u128; 5]; ROUNDS];
    let mut dice = Dice::new(order);
    for pass in &mut times {
        let mut schedule = [0, 1, 2, 3, 4];
        dice.shuffle(&mut schedule);
        for k in schedule {
            let mut world = World::new(rate, mapped, key);
            let begin = Instant::now();
            let row = black_box(run::<false>(k, &mut world, black_box(q), &mut Vec::new()));
            pass[k] = begin.elapsed().as_nanos();
            assert_eq!(row, checked[k]);
            assert_eq!(world.calls, row.totals.groups.iter().sum::<usize>());
        }
    }
    for (k, name) in METHODS.iter().enumerate() {
        let d = &checked[k];
        let r = d.totals;
        write!(
            out,
            "{name} {} {} {}",
            d.action, d.physical_failures, r.stops
        )
        .unwrap();
        for x in r.groups {
            write!(out, " {x}").unwrap();
        }
        for x in r.cost.into_iter().chain(r.failed) {
            write!(out, " {x}").unwrap();
        }
        for pass in &times {
            let x = pass[k];
            write!(out, " {x}").unwrap();
        }
        writeln!(out).unwrap();
    }
    for i in 0..q.width {
        let a = traces[0][i];
        let b = traces[3][i];
        write!(out, "{}", b.stops).unwrap();
        for x in a
            .cost
            .into_iter()
            .chain(a.failed)
            .chain(b.cost)
            .chain(b.failed)
        {
            write!(out, " {x}").unwrap();
        }
        for x in traces[1][i].groups.into_iter().chain(b.groups) {
            write!(out, " {x}").unwrap();
        }
        writeln!(out).unwrap();
    }
}

fn best(row: &[f64; 8]) -> usize {
    (0..8).min_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap()
}

fn reference(state: State, rate: u16, full: bool, out: &mut impl Write) {
    let mut first = None;
    let mut counts = 0;
    let mut times = [0; ROUNDS];
    let mut lookup = [0; ROUNDS];
    for i in 0..=ROUNDS {
        let mut world = World::new(rate, false, 0);
        let begin = Instant::now();
        let rows = if full {
            exact::table(&mut world, rate, state.t)
        } else {
            vec![exact::cold(&mut world, rate, state)]
        };
        if !full {
            black_box(best(&rows[0]));
        }
        let cost = begin.elapsed().as_nanos();
        if i == 0 {
            counts = world.calls;
            first = Some(rows);
        } else {
            assert_eq!(world.calls, counts);
            assert_eq!(first.as_ref().unwrap(), &rows);
            times[i - 1] = cost;
            if full {
                let mut states: [State; CAP] = std::array::from_fn(|id| exact::state(state.t, id));
                Dice::new((state.t as u64 * 8 + u64::from(rate)) * 10 + i as u64)
                    .shuffle(&mut states);
                let start = Instant::now();
                for s in &states {
                    black_box(best(&rows[roll::code(black_box(*s))]));
                }
                lookup[i - 1] = start.elapsed().as_nanos();
            }
        }
    }
    write!(out, "{counts}").unwrap();
    for x in times.into_iter().chain(lookup) {
        write!(out, " {x}").unwrap();
    }
    writeln!(out).unwrap();
    for row in first.unwrap() {
        writeln!(
            out,
            "{}",
            row.iter().map(f64::to_string).collect::<Vec<_>>().join(" ")
        )
        .unwrap();
    }
}

fn handle(line: &str, out: &mut impl Write) {
    let mut parts = line.split_whitespace();
    let op = parts.next().unwrap();
    let mut number = || parts.next().unwrap().parse::<u64>().unwrap();
    if op == "memory" {
        let peak = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines().find_map(|l| {
                    l.strip_prefix("VmHWM:")?
                        .split_whitespace()
                        .next()?
                        .parse::<u64>()
                        .ok()
                })
            });
        writeln!(out, "{}", peak.unwrap_or(0)).unwrap();
        return;
    }
    if op == "size" {
        writeln!(
            out,
            "{} {} {} {}",
            size_of::<Tape>(),
            size_of::<Row>(),
            size_of::<Groups>(),
            size_of::<[u16; CAP]>()
        )
        .unwrap();
        return;
    }
    let start = State {
        t: number() as i32,
        b: number() as i32,
        g: number() as i32,
        w: number() as i32,
    };
    let rate = number() as u16;
    if op == "query" {
        let width = number() as usize;
        let mapped = number() == 1;
        let key = number();
        let seed = number();
        let order = number();
        let actions = std::array::from_fn(|_| number() as usize);
        compare(
            Query {
                start,
                actions,
                width,
                seed,
            },
            rate,
            mapped,
            key,
            order,
            out,
        );
    } else {
        assert!(matches!(op, "cold" | "table"));
        reference(start, rate, op == "table", out);
    }
}

fn main() {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        handle(&line.unwrap(), &mut out);
        out.flush().unwrap();
    }
}
