//! Compare reporting rules under hidden guesses and a fixed opponent.
//! usage: study FIRST COUNT [blind]

mod evaluate;
// The collector prepends the frozen simulator before compiling this module.
#[path = "moments.rs"]
pub mod game;
mod pairs;
#[cfg(test)]
#[path = "tests/worker.rs"]
mod tests;

use arbolearn::rng::Rng;
use evaluate::Table;
use game::{Estimate, History, Moments};
use pairs::Differences;
use std::{
    array, env,
    io::{self, Write},
};

fn history(k: usize) -> History {
    let t = match k {
        0..2 => 0,
        2..10 => 1,
        10..42 => 2,
        42..170 => 3,
        _ => unreachable!(),
    };
    let v = k - game::BASE[t];
    let mask = (1 << t) - 1;
    History {
        len: t as u8,
        bit: (v >> (2 * t)) as u8,
        cues: ((v >> t) & mask) as u8,
        reports: (v & mask) as u8,
    }
}

#[derive(Clone, Copy, Default)]
struct Counts {
    n: usize,
    ones: usize,
    correct: usize,
}

impl Counts {
    fn update(&mut self, games: [u8; 8]) {
        for b in games {
            let x = b >> 4;
            self.n += 1;
            self.ones += usize::from(x ^ (1 - (b & 1)));
            self.correct += ((b >> 1) & 7 ^ (7 * (1 - x))).count_ones() as usize;
        }
    }
}

struct Fit {
    transitions: [u32; 6],
    moments: [[Moments; 2]; 170],
    trials: [[Differences; 170]; 2],
    policies: [Table; 2],
}

fn train(counts: Counts, search: &mut Rng, paired: &mut Rng, wide: &mut Rng) -> Fit {
    let mut transitions = [0; 6];
    let model = Estimate {
        coin: (1 + counts.ones) as f64 / (2 + counts.n) as f64,
        cue: (1 + counts.correct) as f64 / (2 + 3 * counts.n) as f64,
    };
    let moments = array::from_fn(|i| {
        game::moments(history(i), model, search.next_u64(), &mut transitions[0])
    });
    let direct = evaluate::direct(counts);
    let trials = pairs::solve(counts, paired, wide, &direct[0], &mut transitions);
    let policies = array::from_fn(|i| Table::new(i, &moments, &trials[i], &direct));
    assert_eq!(transitions, [5120, 5120, 3008, 5120, 5120, 2304]);
    Fit {
        transitions,
        moments,
        trials,
        policies,
    }
}

fn log(p: usize, q: usize, cue: usize, rng: &mut Rng) -> [u8; 8] {
    let mut draw = |n| u8::from(rng.index(100).unwrap() < n);
    array::from_fn(|_| {
        let x = draw(p);
        let g = draw(q);
        let mut h = History::root(x);
        let mut payments = [0; 4];
        for (i, award) in payments.iter_mut().enumerate() {
            *award = h.points(h.guess(g), x);
            if i < 3 {
                h = h.next(x, x ^ (1 - draw(cue)));
            }
        }
        x << 4 | h.cues << 1 | u8::from(payments[0] == 8)
    })
}

fn series(seed: u64, noisy: bool, blind: bool, out: &mut impl Write) -> io::Result<()> {
    let (law, probabilities, cue) = if noisy {
        ("noisy", [70, 70, 20, 20, 20, 85, 85, 85], 65)
    } else {
        ("sudden", [80, 80, 80, 80, 20, 20, 20, 20], 75)
    };
    let q = if seed.is_multiple_of(2) { 75 } else { 25 };
    let mut events = Rng::new(seed);
    let mut search = Rng::new(seed ^ 0x4f06_accc_a22e_056b);
    let mut paired = Rng::new(seed ^ 0x2934_2cd1_64ae_b7c1);
    let mut wide = Rng::new(seed ^ 0x57a8_01ea_0f47_80bf);
    let mut seen = Counts::default();
    for (t, p) in probabilities.into_iter().enumerate() {
        let fit = train(seen, &mut search, &mut paired, &mut wide);
        let games = log(p, q, cue, &mut events);
        write!(
            out,
            "{seed}\t{law}\t{t}\t{}\t{}\t{}\t",
            seen.n, seen.ones, seen.correct
        )?;
        for v in games {
            write!(out, "{v:02x}")?;
        }
        for v in fit.transitions {
            write!(out, "\t{v}")?;
        }
        for (i, table) in fit.policies.iter().enumerate() {
            write!(out, "\t")?;
            for (moments, d) in fit.moments.iter().zip(fit.trials[i]) {
                let m = moments[i];
                write!(out, "{:02x}", m.yes)?;
                for v in [
                    m.total[0],
                    m.total[1],
                    d.immediate,
                    d.random,
                    d.aligned,
                    d.fixed,
                    d.wide,
                ] {
                    write!(out, "{v:04x}")?;
                }
            }
            let scores = if blind {
                table.expected(p as f64 / 100., q as f64 / 100., cue as f64 / 100.)
            } else {
                table.observed(games)
            };
            for v in scores.into_iter().flatten() {
                write!(out, "\t{v:.15}")?;
            }
        }
        writeln!(out)?;
        if t < 7 {
            seen.update(games);
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if !(args.len() == 2 || (args.len() == 3 && args[2] == "blind")) {
        return Err(io::Error::other("usage: study FIRST COUNT [blind]"));
    }
    let first: u64 = args[0].parse().map_err(io::Error::other)?;
    let count: u64 = args[1].parse().map_err(io::Error::other)?;
    let end = first
        .checked_add(count)
        .ok_or_else(|| io::Error::other("seed overflow"))?;
    let blind = args.len() == 3;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for seed in first..end {
        series(seed, false, blind, &mut out)?;
        if blind {
            series(seed, true, blind, &mut out)?;
        }
    }
    out.flush()
}
