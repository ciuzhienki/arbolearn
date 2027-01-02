//! Run one schedule per entry in the independently shuffled work list.

#[cfg(test)]
mod checks;
mod rules;
mod world;

use rules::Trial;
use std::io::{self, BufRead, Write};
use std::time::Instant;
use world::{Random, World};

fn run(line: &str, out: &mut impl Write) -> io::Result<()> {
    let f: Vec<_> = line.split_ascii_whitespace().collect();
    assert_eq!(f.len(), 11);
    let seed = |i: usize| f[i].parse::<u64>().unwrap();
    let start = Instant::now();
    let mut menu = World::new(f[0], seed(2), seed(3));
    let setup = start.elapsed().as_nanos();
    let start = Instant::now();
    menu.permute(seed(4));
    let permute = start.elapsed().as_nanos();
    let mut jobs = Vec::new();
    for (j, b) in [64, 512].into_iter().enumerate() {
        for method in f[9 + j].split(',') {
            jobs.push((method, b, seed(7 + j) as u32));
        }
    }
    let search = seed(5);
    Random::new(seed(6)).shuffle(&mut jobs);
    let mut rows = Vec::new();
    for (name, b, k) in jobs {
        let start = Instant::now();
        let mut trial = Trial::new(&menu, b);
        let action = trial.play(name, b, search, k);
        let time = start.elapsed().as_nanos();
        assert_eq!(trial.trace.len(), b);
        assert!(trial.visits[action] > 0);
        assert_eq!(
            trial.initial,
            u32::from(!matches!(name, "B3" | "ASH" | "Cycle"))
        );
        rows.push((b, name, action, trial.initial, time, trial.trace));
    }
    let start = Instant::now();
    let labels = menu.truth();
    let oracle = start.elapsed().as_nanos();
    write!(
        out,
        "W {} {} {} {} {setup} {permute} {oracle} {}",
        f[0],
        f[1],
        menu.scale,
        menu.denominator,
        rows.len()
    )?;
    for value in labels {
        write!(out, " {value}")?;
    }
    writeln!(out)?;
    for (b, name, action, initial, time, trace) in rows {
        write!(out, "D {b} {name} {action} {initial} {time}")?;
        for (i, x) in trace {
            write!(out, " {i}:{x}")?;
        }
        writeln!(out)?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        run(&line?, &mut out)?;
    }
    out.flush()
}
