//! Train once and evaluate mixtures without ever receiving the physical query assignment.
// usage: worker R I L M A S D TASK SETTING PHASE WITNESS [CONTROLS]

#[allow(dead_code)]
#[path = "../average.rs"]
mod average;
#[allow(dead_code)]
#[path = "../learn.rs"]
mod learn;
mod mix;
#[allow(dead_code)]
#[path = "../loss.rs"]
mod objective;
#[allow(dead_code)]
#[path = "../missing/planning.rs"]
mod planning;
#[allow(dead_code)]
#[path = "../regions/task.rs"]
mod region;
mod sampling;
mod task {
    pub use super::region::{ACTIONS, GAMMA, Row, Sample, TRAIN, draw, support};
    pub fn features(row: usize) -> [f64; 3] {
        if row < 126 {
            return super::region::features(row);
        }
        assert!(row < 138);
        [
            if row < 132 { -0.875 } else { 0.875 },
            (row / 2 % 3) as f64 - 1.,
            2. * (row % 2) as f64 - 1.,
        ]
    }
}

use average::{Average, Rule};
use learn::{Learner, Model, scores};
use region::TEST;
use std::io::{self, Write};
use std::time::Instant;
use task::TRAIN;

type Table = [(f64, u16, u16); 90];
type Clock = [u128; 42];
const RULES: [Rule; 7] = [
    Rule::Uniform,
    Rule::Ema(0.25),
    Rule::Ema(0.5),
    Rule::Swa(2),
    Rule::Swa(3),
    Rule::Swa(5),
    Rule::Swa(7),
];

// Unobserved labels have zero residual. Cancel the reference learner's division by three actions.
mod loss {
    pub use crate::objective::{Metrics, Moment, PAIRS};
    use crate::task::Row;

    #[allow(dead_code)]
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum Loss {
        Masked,
        Reliable,
        Warm,
    }

    impl Loss {
        pub fn gradient(
            self,
            q: Row,
            y: Row,
            evidence: &mut [Moment],
            age: usize,
        ) -> (Metrics, Row) {
            let mut n = 0;
            let truth = std::array::from_fn(|i| {
                if y[i] == f64::NEG_INFINITY {
                    q[i]
                } else {
                    assert!(y[i].is_finite());
                    n += 1;
                    y[i]
                }
            });
            assert_eq!(n, 1);
            let (mut metrics, slopes) =
                crate::objective::Loss::Huber.gradient(q, truth, evidence, age);
            metrics.common *= 3.;
            metrics.objective *= 3.;
            (metrics, slopes.map(|s| 3. * s))
        }
    }
}

fn timed<T>(clock: &mut u128, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let value = f();
    *clock += start.elapsed().as_nanos();
    value
}

fn greedy<T: PartialOrd>(q: [T; 3]) -> u8 {
    (1..3).fold(0, |a, b| if q[b] > q[a] { b } else { a }) as u8
}

struct History {
    end: usize,
    averages: [Average; 7],
    witness: Vec<Model>,
    ns: Clock,
}

impl History {
    fn new(end: usize) -> Self {
        Self {
            end,
            averages: RULES.map(|r| Average::new(r, 9)),
            witness: Vec::new(),
            ns: [0; 42],
        }
    }

    fn observe(&mut self, learner: &Learner, audit: bool) {
        let i = learner.step;
        if i < self.end / 3 || !i.is_multiple_of(self.end / 12) {
            return;
        }
        for (k, m) in self.averages.iter_mut().enumerate() {
            timed(&mut self.ns[3 + k], || m.push(&learner.online, &[])).unwrap();
        }
        if audit {
            self.witness.push(learner.online);
        }
    }

    fn emit(
        &mut self,
        data: &Table,
        controls: &[u64],
        gap: bool,
        offset: usize,
        out: &mut Vec<u8>,
    ) {
        for (r, k, n) in data {
            out.extend(r.to_le_bytes());
            out.extend(k.to_le_bytes());
            out.extend(n.to_le_bytes());
        }
        let xs = *region::ANCHORS.get().unwrap();
        let ns = &mut self.ns;
        let plans = mix::Plans::new(xs, data, &mut ns[10..15]);
        let coverage = timed(&mut ns[15], || {
            data.iter().filter(|v| v.2 > 0).count() as f64 / 30.
        });
        let quality = timed(&mut ns[16], || mix::reliability(xs, data));
        out.extend(coverage.to_le_bytes());
        out.extend(quality.to_le_bytes());
        let routing = if controls.is_empty() {
            None
        } else {
            Some(timed(&mut ns[17], || {
                mix::route(controls, coverage, quality)
            }))
        };
        let ids = routing.iter().flatten();
        out.extend(ids.clone());
        let all = controls.is_empty() || !self.witness.is_empty();
        let mut active = if all { 127 } else { 0u8 };
        for &id in ids {
            let (n, _, w) = mix::decode(id);
            if w > 0. {
                active |= 1 << n;
            }
        }
        out.push(active);
        let count = if gap { TEST } else { 12 };
        let start = if gap { TRAIN } else { TRAIN + TEST };
        let points = |i: usize| {
            if gap {
                region::midpoint(i)
            } else if i < 6 {
                0.0625
            } else {
                0.9375
            }
        };
        let mut neural = [[[0f32; 3]; TEST]; 7];
        let mut tables = [[[0f64; 3]; TEST]; 3];
        for k in 0..10 {
            let j = (k + offset) % 10;
            if j < 7 && (active >> j) & 1 != 0 {
                let model = self.averages[j].weights().unwrap().try_into().unwrap();
                timed(&mut ns[18 + j], || {
                    for (i, q) in neural[j][..count].iter_mut().enumerate() {
                        *q = scores(model, start + i);
                    }
                });
            } else if j >= 7 {
                timed(&mut ns[18 + j], || {
                    for (i, q) in tables[j - 7][..count].iter_mut().enumerate() {
                        *q = plans.predict(j - 7, i, points(i));
                    }
                });
            }
        }
        for (j, values) in neural.iter().enumerate() {
            if (active >> j) & 1 != 0 {
                for v in values[..count].iter().flatten() {
                    out.extend(v.to_le_bytes());
                }
            }
        }
        if all {
            for values in &tables {
                for v in values[..count].iter().flatten() {
                    out.extend(v.to_le_bytes());
                }
            }
        }
        if let Some(ids) = routing {
            let mut actions = [[0u8; TEST]; 7];
            for k in 0..7 {
                let j = (offset + k) % 7;
                let (n, t, w) = mix::decode(ids[j]);
                timed(&mut ns[28 + j], || {
                    for (i, a) in actions[j][..count].iter_mut().enumerate() {
                        *a = if w == 0. {
                            greedy(tables[t][i])
                        } else if w == 1. {
                            greedy(neural[n][i])
                        } else {
                            greedy(std::array::from_fn(|k| {
                                (1. - w) * tables[t][i][k] + w * f64::from(neural[n][i][k])
                            }))
                        };
                    }
                });
                ns[35 + j] =
                    ns[28 + j] + u128::from(w > 0.) * ns[18 + n] + u128::from(w < 1.) * ns[25 + t];
            }
            for row in actions {
                out.extend(&row[..count]);
            }
        }
        if !self.witness.is_empty() {
            assert_eq!(self.witness.len(), 9);
            for v in self.witness.iter().flatten() {
                out.extend(v.to_le_bytes());
            }
        }
    }
}

fn main() -> io::Result<()> {
    let a: Vec<u64> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    assert!(matches!(a.len(), 11 | 31));
    let seeds: [u64; 7] = a[..7].try_into().unwrap();
    assert!((0..7).all(|j| !seeds[..j].contains(&seeds[j])));
    assert!(a[7] < 2 && a[8] < 5 && a[9] < 3 && a[10] < 2 && (a[9] == 0) == (a.len() == 11));
    let mut out = b"BLN\x01".to_vec();
    for v in &a {
        out.extend(v.to_le_bytes());
    }
    let xs = task::support(seeds[2]);
    region::ANCHORS.set(xs).unwrap();
    let mut clock = [0; 3];
    let generator = timed(&mut clock[0], || {
        sampling::Generator::new(xs, seeds, a[8] as usize, a[7] == 1)
    });
    generator.describe(&mut out);
    let mut learner = timed(&mut clock[2], || Learner::new(seeds[1], loss::Loss::Masked));
    let mut data = [(0., 0, 0); 90];
    let mut histories = [336, 672].map(History::new);
    let offset = ((seeds[2] >> 1) % 70) as usize;
    for step in 0..672 {
        let batch = timed(&mut clock[0], || generator.sample(step));
        timed(&mut clock[1], || sampling::accumulate(&mut data, &batch));
        timed(&mut clock[2], || learner.advance(&batch));
        for (j, h) in histories.iter_mut().enumerate() {
            if step >= h.end {
                continue;
            }
            h.observe(&learner, a[10] == 1);
            if learner.step == h.end {
                h.ns[..3].copy_from_slice(&clock);
                let controls = if a[9] == 0 {
                    &[][..]
                } else {
                    &a[11 + j * 10..21 + j * 10]
                };
                h.emit(&data, controls, a[9] == 2, offset, &mut out);
            }
        }
    }
    let mut err = io::stderr().lock();
    writeln!(err, "{}", size_of::<Table>())?;
    for h in histories {
        for x in h.ns {
            writeln!(err, "{x}")?;
        }
    }
    io::stdout().lock().write_all(&out)
}
