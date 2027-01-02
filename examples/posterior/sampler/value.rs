//! One pass per order. Integrate the possible pilot sizes while expanding the pilot after each new label in the held-out list.

use super::Plan;

#[path = "gradient.rs"]
mod gradient;
#[cfg(test)]
#[path = "gradient_tests.rs"]
mod gradient_tests;
pub use gradient::Training;
use gradient::{Step, Trace};

#[derive(Clone, Copy)]
struct Point {
    count: u64,
    increment: u64,
    score: f64,
    weight: f64,
    extra: f64,
    take: f64,
    pass: f64,
}

struct Readout {
    total: u64,
    stop: f64,
    more: f64,
    end: f64,
    repeat: f64,
    rows: Vec<Point>,
}

impl Readout {
    fn new(total: u64, low: u64, high: u64, prior: &[u64], m: &[u64], q: &[f64]) -> Self {
        let stop = low as f64 / high as f64;
        let more = (high - low) as f64 / high as f64;
        let paid: u64 = prior.iter().sum();
        let end = ((total - paid) as f64 + stop * paid as f64) / total as f64;
        let repeat = more * (paid as f64 / total as f64);
        let rows = prior
            .iter()
            .zip(m)
            .zip(q)
            .map(|((&count, &multiplier), &score)| {
                let width = (high - low) as f64;
                let above = (multiplier - low) as f64;
                Point {
                    count,
                    increment: multiplier - low,
                    score,
                    weight: count as f64 * multiplier as f64,
                    extra: count as f64 * (above / high as f64),
                    take: above / width,
                    pass: (high - multiplier) as f64 / width,
                }
            })
            .collect();
        Self {
            total,
            stop,
            more,
            end,
            repeat,
            rows,
        }
    }

    fn ordered<'a>(
        &self,
        list: impl Iterator<Item = &'a usize>,
        seen: &mut [u8],
        epoch: u8,
        mut training: Option<&mut Trace>,
    ) -> Result<f64, &'static str> {
        let mut z = [1., 0., 0., 0.];
        let (mut norm, mut carry, mut value) = (0., 0., 0.);
        let (mut count, mut weight, mut moment) = (0, 0., 0.);
        let (mut prior, mut extra, mut mean) = (self.total as f64, 0., 0.);
        let mut remaining = self.rows.len();
        for &i in list {
            let stamp = seen.get_mut(i).ok_or("invalid label")?;
            if *stamp == epoch {
                continue;
            }
            *stamp = epoch;
            remaining -= 1;
            let row = *self.rows.get(i).ok_or("missing row")?;
            // Before adding i, all smaller pilots have expanded to the same prefix. They can now share one continuation.
            let incoming = carry / (prior + extra);
            let (take, pass) = if remaining == 0 {
                (row.take + self.end * row.pass, self.repeat * row.pass)
            } else {
                (row.take, row.pass)
            };
            if let Some(trace) = training.as_deref_mut() {
                trace.discover(
                    self,
                    row,
                    Step {
                        i,
                        known: count,
                        extra,
                        incoming,
                        envelope: prior,
                        final_discovery: remaining == 0,
                    },
                );
            }
            value += incoming * (extra * mean + prior * take * row.score);
            carry = incoming * prior * pass;

            count += row.count;
            weight += row.weight;
            moment += row.weight * row.score;
            mean = moment / weight;
            extra += row.extra;
            prior = (self.total - count) as f64 + self.stop * count as f64;

            // Scaled probabilities that the first three lists discovered exactly this prefix. The fourth list can add zero labels.
            let ratio = self.end * (self.total as f64 / prior);
            let repeats = self.more * (count as f64 / self.total as f64);
            let mut prev = z[0];
            z[0] = 0.;
            let mut updated = 0.;
            for item in z.iter_mut().skip(1) {
                updated = *item + self.end * prev + repeats * ratio * updated;
                prev = *item;
                *item = updated;
            }
            let start = z[3] * if remaining == 0 { repeats } else { ratio };
            norm += start;
            carry += start;
            if remaining == 0 {
                break;
            }
        }
        if remaining > 0 || norm <= 0. {
            return Err("incomplete discovery order");
        }
        if let Some(trace) = training {
            trace.finish(self, count, extra, carry, norm)?;
        }
        Ok((value + carry * mean) / norm)
    }
}

pub(crate) fn rotations(
    total: u64,
    low: u64,
    high: u64,
    prior: &[u64],
    m: &[u64],
    q: &[f64],
    lists: &[Vec<usize>],
) -> Result<f64, &'static str> {
    let readout = Readout::new(total, low, high, prior, m, q);
    readout.all(lists, q, None)
}

impl Readout {
    fn all(
        &self,
        lists: &[Vec<usize>],
        q: &[f64],
        mut training: Option<&mut Trace>,
    ) -> Result<f64, &'static str> {
        let mut seen = vec![0; self.rows.len()];
        let mut value = 0.;
        for k in 0..4 {
            let (left, right) = lists.split_at_checked(k).ok_or("missing list")?;
            let word = right.iter().chain(left).flatten();
            value += self.ordered(
                word.clone(),
                &mut seen,
                2 * k as u8 + 1,
                training.as_deref_mut(),
            )?;
            value += self.ordered(
                word.rev(),
                &mut seen,
                2 * k as u8 + 2,
                training.as_deref_mut(),
            )?;
        }
        bounded(value / 8., q)
    }
}

// Keep exact constants. Correct only rounding errors within the reference tolerance. A larger excursion is an error even inside the unit interval.
pub(crate) fn bounded(value: f64, scores: &[f64]) -> Result<f64, &'static str> {
    let lo = scores.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !value.is_finite() || value < lo - 1e-11 || value > hi + 1e-11 {
        return Err("invalid value");
    }
    Ok(value.clamp(lo, hi))
}

impl Plan {
    /// Return a floating estimate before consuming the four draws.
    /// Use the original scores in the order of `needs`.
    pub fn value(&self, m: &[u64], scores: &[f64]) -> Result<f64, &'static str> {
        self.check_replies(m, scores)?;
        rotations(
            self.total,
            self.low,
            self.high,
            &self.prior,
            m,
            scores,
            &self.rows,
        )
    }

    /// Compute the bounded payoff and a separate signed correction for training in one sweep over each order.
    pub fn training(&self, m: &[u64], scores: &[f64]) -> Result<Training, &'static str> {
        self.check_replies(m, scores)?;
        let readout = Readout::new(self.total, self.low, self.high, &self.prior, m, scores);
        let mut trace = Trace::new(self);
        let value = readout.all(&self.rows, scores, Some(&mut trace))?;
        Ok(trace.target(value))
    }

    pub(super) fn check_replies(&self, m: &[u64], scores: &[f64]) -> Result<(), &'static str> {
        if self.rows.len() != 4
            || m.len() != self.needs.len()
            || scores.len() != m.len()
            || m.iter().any(|x| !(self.low..=self.high).contains(x))
            || scores.iter().any(|x| !(-1.0..=1.0).contains(x))
        {
            return Err("expected four lists and valid paid rows");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    // Cover partial menus too. The unobserved prior enters the denominator.
    #[test]
    fn conditional_values() {
        let m = u64::MAX;
        let cases: &[(&[u64], u64, u64, &[u64])] = &[
            (&[1, 1, 1], 1, 3, &[1, 2, 3]),
            (&[4, 1, 7, 2], 3, 19, &[19, 8, 4, 3]),
            (&[m - 4, 1, 2, 1], 1, m, &[1, m, m / 2, 1]),
            (&[1, 2, m - 4, 1], m - 1, m, &[m, m - 1, m, m - 1]),
            (&[2, 1, 3, m - 6], 1, m, &[m, 2, 1, m - 1]),
        ];
        println!();
        for &(p, l, h, mult) in cases {
            let n = p.len();
            let mut covered = BTreeSet::new();
            let scores = &[-1., 0.25, 1., -0.5][..n];
            for code in 0..n.pow(n as u32) {
                let mut order = Vec::new();
                for k in 0..n {
                    let a = (code / n.pow(k as u32)) % n;
                    if !order.contains(&a) {
                        order.push(a);
                    }
                }
                if !covered.insert(order.clone()) {
                    continue;
                }
                let prior: Vec<_> = order.iter().map(|&i| p[i]).collect();
                let q: Vec<_> = order.iter().map(|&i| scores[i]).collect();
                let m: Vec<_> = order.iter().map(|&i| mult[i]).collect();
                let read = Readout::new(p.iter().sum(), l, h, &prior, &m, &q);
                let mut seen = vec![0; order.len()];
                let path: Vec<_> = (0..order.len()).collect();
                let value = read.ordered(path.iter(), &mut seen, 1, None).unwrap();
                assert!((-1. - 1e-11..=1. + 1e-11).contains(&value));
                let csv = |xs: &[u64]| {
                    xs.iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(",")
                };
                let indices = order.iter().map(ToString::to_string).collect::<String>();
                println!("VALUE {l} {h} {} {} {indices} {value}", csv(p), csv(mult));
            }
            assert_eq!(covered.len(), if n == 3 { 15 } else { 64 });
        }
    }
}
