//! Compare a complete fixed extension with a provably redundant pair omitted.
#[allow(dead_code, reason = "Only the two fixed placements are measured here.")]
#[path = "../increment/schedule.rs"]
mod schedule;

use arbolearn::{
    model::{self, Evaluator, ModelSearch, Prediction, Transition},
    rl::{
        Discrete,
        planning::{Measured, Model},
    },
    rng::Rng,
    search::{Config, Interior, Noise, RootPolicy, Spec},
};
use schedule::{Distribution, Evidence, Plan, Rule};
use std::{
    cmp::Reverse,
    io::{self, BufRead, BufWriter, Write},
    ops::Deref,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const FULL: u128 = 10_000_u128.pow(8);
const LIMIT: u128 = FULL / 100 * 95;
const LEVELS: [usize; 2] = [4, 16];

include!(env!("STOP_PLANNER"));

struct Guard {
    tables: [Table; 2],
    scale: [i32; 2],
}

impl Deref for Guard {
    type Target = [Table];
    fn deref(&self) -> &Self::Target {
        &self.tables
    }
}

impl Guard {
    fn build(prior: usize, sizes: [bool; 2]) -> Self {
        let tables = std::array::from_fn(|i| {
            if !sizes[i] {
                return Vec::new();
            }
            let mut values = table(LEVELS[i] + 16 + 2 * prior);
            if prior == 1 {
                // Two pseudo-observations add a success and a failure to each score.
                values.remove(0);
                values.pop();
                for row in &mut values {
                    row.remove(0);
                    row.pop();
                }
            }
            values
        });
        let scale = if prior == 0 { [17, 11] } else { [3, 2] };
        Self { tables, scale }
    }

    fn matches(&self, other: &Self) -> bool {
        self.scale == other.scale
            && self
                .iter()
                .zip(other.iter())
                .all(|(x, y)| x.is_empty() || x == y)
    }
}

fn draw(rng: &mut Rng, law: usize) -> Observations {
    let n = if rng.next_u64() & 1 == 0 { 2 } else { 8 };
    let rates: [f64; 32] = std::array::from_fn(|_| {
        let x = rng.open01();
        if law == 0 {
            return x;
        }
        let y = rng.open01();
        rng.open01().clamp(x.min(y), x.max(y))
    });
    let mut trials = Rng::new(rng.next_u64());
    let mut bits = |size| {
        rates.map(|p| (0..size).fold(0u16, |v, j| v | (u16::from(trials.open01() < p) << j)))
    };
    Observations {
        seed: rng.next_u64(),
        n,
        a: bits(n),
        b: bits(n),
        paid: bits(16),
    }
}

type Inputs = [Observations; 8];

fn generate(seed: u64, law: usize) -> (Inputs, u128) {
    let start = Instant::now();
    let mut rng = Rng::new(seed);
    let data = std::array::from_fn(|_| draw(&mut rng, law));
    (data, start.elapsed().as_nanos())
}

fn order(i: usize) -> [(usize, usize); 16] {
    let offsets = [0, 1, 7, 2, 6, 3, 5, 4];
    std::array::from_fn(|j| {
        let cell = (i + offsets[j / 2]) % 8;
        (cell, (cell + i / 8 + j) % 2)
    })
}

struct Run {
    cell: usize,
    method: usize,
    build: u128,
    release: u128,
    result: Record,
}

fn measure(cell: usize, method: usize, data: &Inputs, warm: &Guard) -> Result<Run> {
    let rule = if method == 0 {
        Rule::Fixed([1; 8])
    } else {
        Rule::FixedStop([1; 8])
    };
    let (build, release, result) = if cell.is_multiple_of(2) {
        let start = Instant::now();
        let mut sizes = [false; 2];
        for x in data {
            sizes[usize::from(x.n == 8)] = true;
        }
        let cold = Guard::build(cell / 2 % 2, sizes);
        let build = start.elapsed().as_nanos();
        let decision = decide(data, rule, 32, &cold, &[])?;
        if !cold.matches(warm) {
            return Err("cold table mismatch".into());
        }
        let start = Instant::now();
        drop(cold);
        (build, start.elapsed().as_nanos(), decision)
    } else {
        (0, 0, decide(data, rule, 32, warm, &[])?)
    };
    Ok(Run {
        cell,
        method,
        build,
        release,
        result,
    })
}

fn collect(out: &mut impl Write, line: &str, index: usize, warm: &[Guard; 8]) -> Result<()> {
    let keys = line
        .split('\t')
        .map(str::parse::<u64>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if keys.len() != 3 || keys[0] != index as u64 || keys[1] == keys[2] {
        return Err("bad input".into());
    }
    let data = [generate(keys[1], 0), generate(keys[2], 1)];
    let mut jobs = Vec::with_capacity(16);
    for (cell, method) in order(index) {
        jobs.push(measure(
            cell,
            method,
            &data[cell / 4].0,
            &warm[cell / 2 * 2 + method],
        )?);
    }
    writeln!(
        out,
        "P\t{index}\t{}\t{}\t{}\t{}",
        keys[1], keys[2], data[0].1, data[1].1
    )?;
    for (inputs, _) in &data {
        for x in inputs {
            write!(out, "R\t{}\t{}\t", x.n, x.seed)?;
            for j in 0..32 {
                write!(out, "{:04x}{:04x}{:04x}", x.a[j], x.b[j], x.paid[j])?;
            }
            writeln!(out)?;
        }
    }
    for run in jobs {
        let d = run.result;
        write!(
            out,
            "D\t{}\t{}\t{}\t{}\t{}\t{}",
            run.cell, run.method, d.masks[0], d.masks[1], run.build, run.release
        )?;
        for t in d.times {
            write!(out, "\t{t}")?;
        }
        for (n, c) in d.cells.iter().enumerate() {
            write!(out, "\t{}", d.plan.pairs[n])?;
            for v in c.actions.into_iter().chain(c.counts) {
                write!(out, ",{v}")?;
            }
            for h in &c.hits[..c.counts[0] / 2] {
                write!(out, ",{h}")?;
            }
        }
        writeln!(out)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut lines = io::stdin().lock().lines();
    let panel = lines.next().ok_or("missing panel")??;
    let mut out = BufWriter::new(io::stdout().lock());
    writeln!(out, "T\t{panel}\t{}", std::env::consts::ARCH)?;
    let mut clocks = [0; 8];
    let warm: [Guard; 8] = std::array::from_fn(|i| {
        let now = Instant::now();
        let guard = Guard::build(i / 2 % 2, [true; 2]);
        clocks[i] = now.elapsed().as_nanos();
        guard
    });
    for (i, guard) in warm.iter().enumerate() {
        write!(out, "W\t{i}\t{}", clocks[i])?;
        for v in guard.iter().flatten().flatten() {
            write!(out, "\t{v}")?;
        }
        writeln!(out)?;
    }
    for (i, line) in lines.enumerate() {
        collect(&mut out, &line?, i, &warm)?;
    }
    for (i, guard) in warm.into_iter().enumerate() {
        let start = Instant::now();
        drop(guard);
        clocks[i] = start.elapsed().as_nanos();
    }
    write!(out, "Z")?;
    for t in clocks {
        write!(out, "\t{t}")?;
    }
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basis_point_boundary_and_strict_improvement() {
        let mut guard = Guard::build(0, [true, false]);
        let mut rows = std::array::from_fn(|_| Evidence {
            n: 4,
            level: 0,
            chosen: 12,
            best: 19,
            next: [4; 8],
        });
        let test = |data: &[Evidence; 8], g: &Guard| {
            schedule::assign(Rule::FixedStop([1; 8]), 32, data, g, &[]).pairs
        };
        guard.tables[0][12][20] = 500;
        assert_eq!(test(&rows, &guard), [1; 8]);
        rows[1].best = 20;
        assert_eq!(test(&rows, &guard), [1, 0, 1, 1, 1, 1, 1, 1]);
        guard.tables[0][12][20] = 501;
        assert_eq!(test(&rows, &guard), [0; 8]);
    }

    #[test]
    fn both_priors_and_single_precision() -> Result<()> {
        for a in 0..2 {
            let warm = Guard::build(a, [true; 2]);
            for level in 0..2 {
                let mut data = generate(3947, a).0;
                let template = data.iter().find(|x| x.n == [2, 8][level]).unwrap().clone();
                data.fill(template);
                let full = measure(2 * a, 0, &data, &warm)?.result;
                let stop = measure(2 * a, 1, &data, &warm)?.result;
                assert_eq!(full.masks, stop.masks);
                for (f, s) in full.cells.iter().zip(stop.cells) {
                    assert_eq!(f.actions[4], s.actions[4]);
                    assert!(f.counts[2] >= s.counts[2]);
                }
            }
        }
        Ok(())
    }
}
