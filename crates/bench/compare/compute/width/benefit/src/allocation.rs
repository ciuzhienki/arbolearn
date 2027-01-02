//! Allocate whole searches before receiving any of their results.

use super::{
    POOL, Result,
    tasks::{Input, standardize},
};
use std::{cmp::Reverse, io::Write, time::Instant};

pub const LEVELS: [u8; 4] = [0, 1, 2, 4];
const LIMIT: usize = 2 * POOL;
const SCALE: f64 = 1e9;

type Assignment = [u8; POOL];
type Scores = [i64; 4];

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct Entry {
    gain: i64,
    tie: Reverse<Assignment>,
}

// The first coordinate in the ordering maximizes total gain. The second prefers the earliest assignment.
fn allocate(scores: &[Scores], margin: i64, cap: usize) -> Result<(Assignment, Assignment)> {
    let mut table = [None; LIMIT + 1];
    table[0] = Some(Entry {
        gain: 0,
        tie: Reverse([0; POOL]),
    });
    for (i, row) in scores.iter().enumerate() {
        let mut next = [None; LIMIT + 1];
        for (spent, cell) in table.into_iter().enumerate() {
            let Some(entry) = cell else { continue };
            for (&gain, level) in row.iter().zip(LEVELS) {
                let Some(slot) = next.get_mut(spent + usize::from(level)) else {
                    continue;
                };
                let mut plan = entry.tie.0;
                *plan.get_mut(i).ok_or("too many roots")? = level;
                let total = entry.gain.checked_add(gain).ok_or("gain overflow")?;
                let candidate = Entry {
                    gain: total,
                    tie: Reverse(plan),
                };
                *slot = (*slot).max(Some(candidate));
            }
        }
        table = next;
    }
    let exact = table
        .get(cap)
        .copied()
        .flatten()
        .ok_or("no full assignment")?;
    let best = table
        .iter()
        .take(cap + 1)
        .flatten()
        .max()
        .ok_or("empty table")?;
    let cheap = table
        .iter()
        .take(cap + 1)
        .flatten()
        .find(|x| x.gain >= best.gain - margin)
        .ok_or("missing optimum")?;
    Ok((exact.tie.0, cheap.tie.0))
}

fn disagreement(input: &Input) -> f64 {
    input
        .q
        .iter()
        .zip(&input.r)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max)
}

fn peak(row: &[f64]) -> f64 {
    row.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn opportunity(input: &Input) -> f64 {
    let best = input
        .q
        .iter()
        .zip(&input.r)
        .map(|(x, y)| x + y)
        .fold(f64::NEG_INFINITY, f64::max);
    0.5 * (peak(&input.q) + peak(&input.r) - best)
}

fn features(input: &Input) -> Result<[f64; 7]> {
    let mut mean = input
        .q
        .iter()
        .zip(&input.r)
        .map(|(a, b)| (a + b) * 0.5)
        .collect::<Vec<_>>();
    let logits = standardize(&mean);
    let total = logits.iter().map(|x| x.exp()).sum::<f64>();
    let entropy = logits
        .iter()
        .map(|x| {
            let p = x.exp() / total;
            -p * p.ln()
        })
        .sum();
    mean.sort_by(|a, b| b.total_cmp(a));
    let [best, second, ..] = mean.as_slice() else {
        return Err("need two actions".into());
    };
    Ok([
        1.,
        *best,
        best - second,
        best - mean.last().ok_or("empty forecast")?,
        entropy,
        disagreement(input),
        opportunity(input),
    ])
}

fn split(inputs: &[Input], score: fn(&Input) -> f64) -> Result<Assignment> {
    let mut values = inputs
        .iter()
        .enumerate()
        .map(|(i, input)| (i, (score(input) * SCALE).round() as i64))
        .collect::<Vec<_>>();
    values.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut slots = [0; POOL];
    for (index, _) in values.into_iter().take(POOL / 2) {
        *slots.get_mut(index).ok_or("invalid split")? = 4;
    }
    Ok(slots)
}

fn predict(input: &Input, fits: &[f64]) -> Result<Scores> {
    let x = features(input)?;
    let mut row = [0; 4];
    if fits.len() != 3 * x.len() {
        return Err("invalid predictor shape".into());
    }
    for (slot, weights) in row.iter_mut().skip(1).zip(fits.chunks_exact(x.len())) {
        let estimate = x.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>();
        if !estimate.is_finite() || estimate.abs() > 1e7 {
            return Err("invalid predicted gain".into());
        }
        *slot = (estimate * SCALE).round() as i64;
    }
    Ok(row)
}

pub fn report(
    out: &mut impl Write,
    inputs: &[Input],
    budget: u32,
    fits: &[f64],
    margin: f64,
) -> Result<()> {
    let start = Instant::now();
    let scores = inputs
        .iter()
        .map(|x| predict(x, fits))
        .collect::<Result<Vec<_>>>()?;
    let (full, cheap) = allocate(
        &scores,
        (POOL as f64 * margin * SCALE).round() as i64,
        LIMIT,
    )?;
    let planning = start.elapsed().as_nanos();
    let start = Instant::now();
    let uncertain = split(inputs, disagreement)?;
    let uncertainty = start.elapsed().as_nanos();
    let start = Instant::now();
    let informed = split(inputs, opportunity)?;
    let information = start.elapsed().as_nanos();
    let start = Instant::now();
    let heuristic = inputs
        .iter()
        .map(|x| {
            let potential = opportunity(x);
            LEVELS.map(|level| {
                (potential * f64::from(level) / f64::from(level + 1) * SCALE).round() as i64
            })
        })
        .collect::<Vec<_>>();
    let (curve, _) = allocate(&heuristic, 0, LIMIT)?;
    let curve_time = start.elapsed().as_nanos();
    let start = Instant::now();
    let cost = cheap.iter().map(|&n| usize::from(n)).sum();
    let (curve_matched, _) = allocate(&heuristic, 0, cost)?;
    let matched_time = start.elapsed().as_nanos();
    write!(
        out,
        "L\t{budget}\t{planning}\t{uncertainty}\t{information}\t{curve_time}\t{matched_time}"
    )?;
    for plan in [full, cheap, uncertain, informed, curve, curve_matched] {
        write!(out, "\t")?;
        for x in plan {
            write!(out, "{x}")?;
        }
    }
    for [_, a, b, c] in scores {
        write!(out, "\t{a},{b},{c}")?;
    }
    writeln!(out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_skip_useless_work_and_preserve_the_exact_cap() -> Result<()> {
        let (full, cheap) = allocate(&[[0; 4]; POOL], 0, LIMIT)?;
        assert_eq!(full, [0, 0, 0, 0, 4, 4, 4, 4]);
        assert_eq!(cheap, [0; POOL]);
        let (full, cheap) = allocate(&[[0, 3, 5, -1]; POOL], 4, LIMIT)?;
        assert_eq!(full, [2; POOL]);
        assert_eq!(cheap, [1, 1, 2, 2, 2, 2, 2, 2]);
        Ok(())
    }
}
