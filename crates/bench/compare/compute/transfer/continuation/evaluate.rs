//! Direct solutions under the fitted model and policy evaluation on a separate law.

use super::{
    Counts,
    game::{History, Moments},
    history,
    pairs::Differences,
};
use std::array;

pub const POLICIES: usize = 14;

pub fn direct(fit: Counts) -> [[u8; 170]; 2] {
    let mut result = [[0; 170]; 2];
    let mut future = [0_i64; 170];
    let p = 1 + fit.ones as i64;
    let q = 1 + (fit.n - fit.ones) as i64;
    let d = 2 + 3 * fit.n as i64;
    for k in (0..170).rev() {
        let h = history(k);
        let yes = if h.bit == 1 {
            fit.correct as i64 + 1
        } else {
            d - fit.correct as i64 - 1
        };
        let scores = [0, 1].map(|r| {
            p * i64::from(h.points(h.guess(1), r)) + q * i64::from(h.points(h.guess(0), r))
        });
        let values = [0, 1].map(|r| {
            let now = scores[usize::from(r)] * d.pow(u32::from(3 - h.len));
            if h.len == 3 {
                now
            } else {
                now + yes * future[h.next(r, 1).index()] + (d - yes) * future[h.next(r, 0).index()]
            }
        });
        result[0][k] = u8::from(scores[1] > scores[0]);
        result[1][k] = u8::from(values[1] > values[0]);
        future[k] = values[1].max(values[0]);
    }
    result
}

pub struct Table {
    votes: [[u8; 170]; POLICIES],
    absent: [bool; 170],
}

impl Table {
    pub fn new(
        level: usize,
        moments: &[[Moments; 2]; 170],
        pairs: &[Differences; 170],
        direct: &[[u8; 170]; 2],
    ) -> Self {
        let mut votes = [[0; 170]; POLICIES];
        let mut absent = [false; 170];
        for k in 0..170 {
            let m = moments[k][level];
            let n = if k < 2 { 64 } else { 8 << level };
            let d = pairs[k];
            let freq = m.yes * (64 / n);
            let best = 64 * m.best(n);
            let mode = 64 * u8::from(2 * m.yes > n);
            let random = 64 * u8::from(d.random > 0);
            let aligned = 64 * u8::from(d.aligned > 0);
            let rules = [
                freq,
                mode,
                best,
                if k < 2 { best } else { freq },
                if k >= 2 { best } else { freq },
                if k >= 42 { best } else { freq },
                random,
                aligned,
                if k < 2 { random } else { aligned },
                64 * u8::from(d.immediate > 0),
                64 * u8::from(d.fixed > 0),
                64 * u8::from(d.wide > 0),
                64 * direct[0][k],
                64 * direct[1][k],
            ];
            for (row, value) in votes.iter_mut().zip(rules) {
                row[k] = value;
            }
            if k >= 42 {
                let correct = history(k).guess(0);
                absent[k] = m.yes == n * (1 - correct);
                assert_eq!(best != 64 * correct, absent[k]);
                assert_eq!(random, 64 * correct);
                assert_eq!(aligned, 64 * correct);
            }
        }
        Self { votes, absent }
    }

    fn walk(&self, policy: usize, h: History, trial: &Trial, mass: f64, totals: &mut [f64; 3]) {
        let key = h.index();
        let p = f64::from(self.votes[policy][key]) / 64.;
        let g = h.guess(trial.g);
        for (r, chance) in [(0, 1. - p), (1, p)] {
            if chance == 0. {
                continue;
            }
            let w = mass * chance;
            totals[0] += w * f64::from(h.points(g, r)) / 32.;
            if h.len == 3 {
                if g != r {
                    totals[1] += w;
                    if policy < 6 && self.absent[key] {
                        totals[2] += w;
                    }
                }
            } else {
                let yes = trial.cues[usize::from(h.len)];
                for (c, prob) in [(0, 1. - yes), (1, yes)] {
                    if prob > 0. {
                        self.walk(policy, h.next(r, c), trial, w * prob, totals);
                    }
                }
            }
        }
    }

    fn scores(&self, trials: &[Trial]) -> [[f64; 3]; POLICIES] {
        array::from_fn(|i| {
            let mut totals = [0.; 3];
            for t in trials {
                self.walk(i, History::root(t.x), t, t.mass, &mut totals);
            }
            totals
        })
    }

    pub fn observed(&self, games: [u8; 8]) -> [[f64; 3]; POLICIES] {
        self.scores(&games.map(|b| Trial {
            x: b >> 4,
            g: (b >> 4) ^ (1 - (b & 1)),
            cues: array::from_fn(|i| f64::from((b >> (3 - i)) & 1)),
            mass: 0.125,
        }))
    }

    pub fn expected(&self, p: f64, q: f64, cue: f64) -> [[f64; 3]; POLICIES] {
        let trials: [Trial; 4] = array::from_fn(|i| {
            let (x, g) = ((i as u8) / 2, (i as u8) % 2);
            Trial {
                x,
                g,
                cues: [if x == 1 { cue } else { 1. - cue }; 3],
                mass: (if x == 1 { p } else { 1. - p }) * (if g == 1 { q } else { 1. - q }),
            }
        });
        self.scores(&trials)
    }
}

struct Trial {
    x: u8,
    g: u8,
    cues: [f64; 3],
    mass: f64,
}
