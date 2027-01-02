//! Fit the world model and allocate visits from completed observations only.

use super::game::{Estimate, History};
use arbolearn::rng::Rng;
use std::{array, cell::Cell};

const WINDOWS: [usize; 5] = [4, 8, 16, 24, 32];
const LOOKBACK: [usize; 5] = [1, 2, 3, 4, 7];
const KEEP: [f64; 5] = [0.5, 0.75, 0.875, 0.9375, 0.96875];
pub const PREFIXES: [u32; 8] = [32, 48, 64, 80, 96, 128, 160, 192];

// Truthful reporting makes the first match observable from the opening reward at game end.
#[derive(Clone, Copy)]
pub struct Completed {
    pub bit: u8,
    pub cues: u8,
    pub opening: u8,
}

impl Completed {
    pub fn guess(self) -> u8 {
        assert!(matches!(self.opening, 2 | 8));
        self.bit ^ u8::from(self.opening == 2)
    }

    pub fn packed(self) -> u8 {
        (self.bit << 4) | (self.cues << 1) | u8::from(self.opening == 8)
    }
}

fn share(p: f64) -> u8 {
    (8. * p).round().clamp(2., 6.) as u8
}

#[derive(Default)]
pub struct Past {
    bits: Vec<u8>,
    errors: Vec<[f64; 5]>,
    decay: [[f64; 2]; 5],
    ones: u32,
    right: u32,
}

pub struct Forecast {
    predicted: [f64; 5],
    pub history: u8,
    pub windows: [u8; 5],
    pub decay: [u8; 5],
    pub adaptive: [u8; 5],
    pub choice: [u8; 5],
}

impl Past {
    fn forecast(&self) -> [f64; 5] {
        WINDOWS.map(|w| {
            let recent = &self.bits[self.bits.len().saturating_sub(w)..];
            if recent.is_empty() {
                return 0.8;
            }
            f64::from(1 + recent.iter().sum::<u8>()) / (2 + recent.len()) as f64
        })
    }

    pub fn observe(&mut self, batch: &[Completed; 8], forecasts: &Forecast) {
        self.errors.push(forecasts.predicted.map(|p| {
            batch
                .iter()
                .map(|game| (p - f64::from(game.bit)).powi(2))
                .sum()
        }));
        for &game in batch {
            let x = game.bit;
            self.bits.push(x);
            for (pair, r) in self.decay.iter_mut().zip(KEEP) {
                for v in pair.iter_mut() {
                    *v *= r;
                }
                pair[usize::from(x)] += 1.;
            }
            self.ones += u32::from(game.guess());
            self.right += if x == 1 {
                game.cues.count_ones()
            } else {
                3 - game.cues.count_ones()
            };
        }
    }
    pub fn allocation(&self) -> Forecast {
        let predicted = self.forecast();
        let windows = predicted.map(share);
        let choice = LOOKBACK.map(|r| {
            let loss: [f64; 5] =
                array::from_fn(|i| self.errors.iter().rev().take(r).map(|e| e[i]).sum());
            let best = loss.into_iter().fold(f64::INFINITY, f64::min);
            loss.iter().rposition(|x| *x <= best + 1e-12).unwrap() as u8
        });
        Forecast {
            predicted,
            history: if self.bits.is_empty() {
                6
            } else {
                share(f64::from(1 + self.bits.iter().sum::<u8>()) / (2 + self.bits.len()) as f64)
            },
            windows,
            choice,
            adaptive: choice.map(|i| windows[usize::from(i)]),
            decay: self.decay.map(|[x, y]| {
                if self.bits.is_empty() {
                    6
                } else {
                    share((1. + y) / (2. + x + y))
                }
            }),
        }
    }

    pub fn counts(&self) -> [u32; 3] {
        [self.bits.len() as u32, self.ones, self.right]
    }

    fn estimate(&self) -> Estimate {
        let [n, g, c] = self.counts();
        Estimate {
            coin: f64::from(1 + g) / f64::from(2 + n),
            cue: f64::from(1 + c) / f64::from(2 + 3 * n),
        }
    }

    // The model uses a single coin denominator and one cue denominator per remaining chance.
    fn plans(&self, h: History, future: &[i64; 170]) -> (u8, u8, i64) {
        let [n, g, c] = self.counts();
        let d = i64::from(2 + 3 * n);
        let yes = if h.bit == 1 {
            i64::from(1 + c)
        } else {
            d - i64::from(1 + c)
        };
        let now = [0, 1].map(|r| {
            i64::from(
                (g as i32 + 1) * h.points(h.guess(1), r)
                    + (1 + (n - g) as i32) * h.points(h.guess(0), r),
            )
        });
        let total = [0, 1].map(|r| {
            let score = now[usize::from(r)] * d.pow(u32::from(3 - h.len));
            if h.len == 3 {
                return score;
            }
            score + yes * future[h.next(r, 1).index()] + (d - yes) * future[h.next(r, 0).index()]
        });
        (
            8 * u8::from(now[1] > now[0]),
            8 * u8::from(total[1] > total[0]),
            total[1].max(total[0]),
        )
    }

    // Only completed observations and a separate stream for simulations cross this boundary.
    pub fn fit(&self, stream: &mut Rng) -> Fit {
        let model = self.estimate();
        let steps = Cell::new(0);
        let roots = array::from_fn(|bit| {
            super::game::search(
                History::root(bit as u8),
                model,
                stream.next_u64(),
                &PREFIXES,
                &steps,
            )
            .try_into()
            .unwrap()
        });
        let mut later = [0; 170];
        let mut greedy = [0; 170];
        let mut plan = [0; 170];
        let mut future = [0; 170];
        for len in (0..4).rev() {
            for bit in 0..2 {
                for cues in 0..1 << len {
                    for reports in 0..1 << len {
                        let h = History {
                            bit,
                            len,
                            cues,
                            reports,
                        };
                        let k = h.index();
                        (greedy[k], plan[k], future[k]) = self.plans(h, &future);
                        if len > 0 {
                            later[h.index()] =
                                super::game::search(h, model, stream.next_u64(), &[8], &steps)[0]
                                    as u8;
                        }
                    }
                }
            }
        }
        assert_eq!(steps.get(), 4800);
        Fit {
            roots,
            later,
            greedy,
            plan,
            steps: steps.get(),
        }
    }
}

pub struct Fit {
    pub roots: [[u32; 8]; 2],
    pub later: [u8; 170],
    pub greedy: [u8; 170],
    pub plan: [u8; 170],
    pub steps: u32,
}
