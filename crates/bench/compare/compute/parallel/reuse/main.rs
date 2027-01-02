//! Charge each request once. The separate memory entry point never runs a timer.

mod model;
// The private build adds the packed module here.
#[cfg(test)]
mod tests;

use model::{CASES, Case, Rows, Street};
use packed::{Graph, Output, Rule, joint};
use std::{
    hint::black_box,
    io::{Read, Write},
    time::Instant,
};

const ARMS: [&str; 9] = [
    "prior", "max", "forward", "reverse", "serial", "plain", "static", "equal", "repack",
];
const ENTRIES: [&str; 3] = ["warm", "table", "street"];

fn slots(graph: &Graph, arm: usize) -> Vec<Output> {
    let n = if arm < 4 { 1 } else { 4 };
    (0..n).map(|_| graph.output()).collect()
}

fn evaluate(graph: &Graph, arm: usize, out: &mut [Output]) -> Result<(), String> {
    match arm {
        0..4 => graph.solve_into(Rule::ALL[arm], &mut out[0]),
        4 => {
            for (rule, o) in Rule::ALL.into_iter().zip(out) {
                graph.solve_into(rule, o)?;
            }
            Ok(())
        }
        5 => joint::solve::<{ joint::SEPARATE }, false>(graph, out.try_into().unwrap()).map(drop),
        6 => joint::solve::<{ joint::SUFFIX }, false>(graph, out.try_into().unwrap()).map(drop),
        7 => joint::solve::<{ joint::EQUAL }, false>(graph, out.try_into().unwrap()).map(drop),
        _ => Err("invalid cached arm".into()),
    }
}

fn finish(rows: Rows, arm: usize) -> Result<Vec<Output>, String> {
    // Each of four handlers can pack its own graph from the same immutable rows.
    // Drop each graph before building the next. Retain the four separate outputs.
    if arm == 8 {
        return Rule::ALL
            .into_iter()
            .map(|rule| rows.graph()?.solve(rule))
            .collect();
    }
    let graph = rows.graph()?;
    drop(rows);
    let mut out = slots(&graph, arm);
    evaluate(&graph, arm, &mut out)?;
    Ok(out)
}

fn poison(values: &mut [Output]) {
    for out in values {
        out.best.fill(-9);
        out.mode.fill(-9);
        out.q.fill(f64::NAN);
        out.values.fill(f64::NAN);
        out.policy.fill(f64::NAN);
    }
}

fn check(expected: &[Output], arm: usize, actual: &[Output]) {
    let reference = if arm < 4 {
        &expected[arm..arm + 1]
    } else {
        expected
    };
    assert_eq!(actual.len(), reference.len());
    for (x, y) in actual.iter().zip(reference) {
        assert_eq!(x.best, y.best);
        assert_eq!(x.mode, y.mode);
        for (a, b) in [(&x.q, &y.q), (&x.values, &y.values), (&x.policy, &y.policy)] {
            assert!(
                a.iter()
                    .map(|v| v.to_bits())
                    .eq(b.iter().map(|v| v.to_bits()))
            );
        }
    }
}

fn order(epoch: usize, scene: usize, entry: usize) -> Vec<usize> {
    let shift = epoch + 3 * scene + 5 * entry;
    let mut a: Vec<_> = [0, 1, 7, 2, 6, 3, 5, 4].map(|j| (j + shift) % 8).into();
    if entry != 0 {
        a.insert(shift % 9, 8);
    }
    a
}

fn measure<T>(op: impl FnOnce() -> T) -> (T, u128) {
    let before = Instant::now();
    let x = black_box(op());
    (x, before.elapsed().as_nanos())
}

fn block(epoch: usize, scene: usize) -> Result<(), String> {
    let case = CASES[scene];
    let name = case.name;
    let street = Street::new(epoch);
    let (prices, distance_ns) = measure(|| street.distances(case));
    let (rows, rows_ns) = measure(|| Rows::build(case, &prices, epoch));
    let (graph, pack_ns) = measure(|| rows.graph());
    let graph = graph?;
    drop(rows);
    let mut truth = slots(&graph, 4);
    evaluate(&graph, 4, &mut truth)?;
    let mut workspace: [Output; 4] = std::array::from_fn(|_| graph.output());
    poison(&mut workspace);
    let last = joint::solve::<{ joint::SUFFIX }, true>(&graph, &mut workspace)?;
    check(&truth, 6, &workspace);
    poison(&mut workspace);
    let same = joint::solve::<{ joint::EQUAL }, true>(&graph, &mut workspace)?;
    check(&truth, 7, &workspace);
    drop(workspace);
    let (s, a, e) = case.shape();
    println!(
        "setup\t{epoch}\t{name}\t{s}\t{a}\t{e}\t{distance_ns}\t{rows_ns}\t{pack_ns}\t{}\t{}\t{}\t{}\t{}",
        last.actions, last.outcomes, same.actions, same.outcomes, same.probes
    );
    for start in 0..3 {
        let entry = (epoch + scene + start) % 3;
        let repeats = if entry != 2 && scene == 0 { 8 } else { 1 };
        for (position, arm) in order(epoch, scene, entry).into_iter().enumerate() {
            let mut ns = 0;
            if entry == 0 {
                let mut out = slots(&graph, arm);
                poison(&mut out);
                evaluate(&graph, arm, &mut out)?;
                check(&truth, arm, &out);
                for _ in 0..repeats {
                    let (ok, t) = measure(|| evaluate(black_box(&graph), arm, black_box(&mut out)));
                    ok?;
                    ns += t;
                    check(&truth, arm, black_box(&out));
                }
            } else {
                for _ in 0..repeats {
                    let (out, t) = measure(|| {
                        let table = if entry == 1 {
                            Rows::build(case, black_box(&prices), epoch)
                        } else {
                            Rows::build(case, &black_box(&street).distances(case), epoch)
                        };
                        finish(table, arm)
                    });
                    ns += t;
                    check(&truth, arm, black_box(&out?));
                }
            }
            println!(
                "time\t{epoch}\t{name}\t{}\t{position}\t{}\t{repeats}\t{ns}",
                ENTRIES[entry], ARMS[arm]
            );
        }
    }
    Ok(())
}

fn watermark(case: Case, epoch: usize, entry: &str, arm: usize) -> Result<(), String> {
    // This process makes one request without reference outputs.
    let table = match entry {
        "table" => {
            let mut bytes = vec![0; 4 * case.hubs * case.hubs];
            std::io::stdin()
                .read_exact(&mut bytes)
                .map_err(|e| e.to_string())?;
            let prices: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            drop(bytes);
            Rows::build(case, &prices, epoch)
        }
        "street" => Rows::build(case, &Street::new(epoch).distances(case), epoch),
        _ => return Err("unknown entry".into()),
    };
    let out = finish(table, arm)?;
    let status = std::fs::read_to_string("/proc/self/status").map_err(|e| e.to_string())?;
    let peak = status
        .lines()
        .find(|s| s.starts_with("VmHWM:"))
        .ok_or("missing VmHWM")?;
    let kb = peak
        .split_whitespace()
        .nth(1)
        .ok_or("missing value")?
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    println!("peak\t{epoch}\t{}\t{entry}\t{}\t{kb}", case.name, ARMS[arm]);
    black_box(out);
    Ok(())
}

fn named(name: &str) -> Result<Case, String> {
    CASES
        .into_iter()
        .find(|c| c.name == name)
        .ok_or_else(|| "unknown case".into())
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [run] if run == "bench" || run == "pilot" => {
            let epochs = if run == "pilot" { 24..25 } else { 0..24 };
            for epoch in epochs {
                let mut cases = Vec::from([0, 1, 3, 2].map(|j| (j + epoch) % 4));
                cases.insert(epoch % 5, 4);
                for scene in cases {
                    block(epoch, scene)?;
                }
            }
            Ok(())
        }
        [cmd, name, revision] if cmd == "prices" => {
            let epoch = revision.parse().map_err(|_| "invalid revision")?;
            let prices = Street::new(epoch).distances(named(name)?);
            let data: Vec<_> = prices.into_iter().flat_map(u32::to_le_bytes).collect();
            std::io::stdout()
                .write_all(&data)
                .map_err(|e| e.to_string())
        }
        [cmd, name, revision, entry, arm] if cmd == "peak" => {
            let epoch = revision.parse().map_err(|_| "invalid revision")?;
            let i = ARMS.iter().position(|v| v == arm).ok_or("unknown arm")?;
            watermark(named(name)?, epoch, entry, i)
        }
        _ => Err(
            "expected bench, pilot, prices CASE REVISION, or peak CASE REVISION ENTRY ARM".into(),
        ),
    }
}
