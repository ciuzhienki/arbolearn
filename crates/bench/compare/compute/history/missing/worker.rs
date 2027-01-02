//! Fit one coverage and presentation pair without access to gap coordinates in the simulator.
// usage: worker REPLAY INITIAL LAYOUT MASK ANCHOR TASK VISIBLE SHUFFLE BLIND WITNESS FIX336 FIX672

#[allow(dead_code)]
#[path = "../average.rs"]
mod average;
#[allow(dead_code)]
#[path = "../learn.rs"]
mod learn;
#[allow(dead_code)]
#[path = "../loss.rs"]
mod objective;
mod planning;
mod sampling;
#[allow(dead_code)]
#[path = "../regions/task.rs"]
mod task;

use average::{Average, Rule};
use learn::{Learner, Model, scores};
use std::io::{self, Write};
use std::time::Instant;
use task::{TEST, TRAIN};

type Table = [(f64, u16, u16); 90];
type Clock = [u128; 34];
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

fn choose(q: [f32; 3], count: &mut u8) -> u8 {
    let a = greedy(q);
    *count += u8::from(q.iter().filter(|&&v| v == q[a as usize]).count() > 1);
    a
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
            ns: [0; 34],
        }
    }

    fn observe(&mut self, learner: &Learner, audit: bool) {
        let i = learner.step;
        if i < self.end / 3 || !i.is_multiple_of(self.end / 12) {
            return;
        }
        for (k, m) in self.averages.iter_mut().enumerate() {
            timed(&mut self.ns[14 + k], || m.push(&learner.online, &[])).unwrap();
        }
        if audit {
            self.witness.push(learner.online);
        }
    }

    fn emit(
        &mut self,
        current: &Model,
        data: &Table,
        fixed: usize,
        blind: bool,
        offset: usize,
        out: &mut Vec<u8>,
    ) {
        for &(r, k, n) in data {
            out.extend(r.to_le_bytes());
            out.extend(k.to_le_bytes());
            out.extend(n.to_le_bytes());
        }
        let xs = *task::ANCHORS.get().unwrap();
        let models: [&Model; 8] = std::array::from_fn(|k| {
            if k == 7 {
                current
            } else {
                self.averages[k].weights().unwrap().try_into().unwrap()
            }
        });
        let ns = &mut self.ns;
        let local = timed(&mut ns[3], || planning::complete(xs, data));
        let pool = timed(&mut ns[4], || planning::pool(data));
        let shared = timed(&mut ns[5], || planning::fill_from_pool(data, &pool));
        let plans = planning::Plans::new(xs, &pool, &local, &mut ns[6..9]);
        let mut ties = [0u8; 8];
        let observed: [[u8; TRAIN]; 7] = timed(&mut ns[9], || {
            std::array::from_fn(|k| {
                std::array::from_fn(|i| choose(scores(models[k], i), &mut ties[k]))
            })
        });
        let last: [u8; TRAIN] = timed(&mut ns[10], || {
            std::array::from_fn(|i| choose(scores(current, i), &mut ties[7]))
        });
        let tables: [[u8; TRAIN]; 3] = timed(&mut ns[11], || {
            std::array::from_fn(|k| std::array::from_fn(|i| plans.act(k, i, xs[i / 6], false)))
        });
        out.extend(observed.iter().flatten());
        out.extend(last);
        out.extend(ties);
        out.extend(tables.into_iter().flatten());
        let mut indices = [0; 2];
        for (j, model) in [&local, &shared].into_iter().enumerate() {
            let (winner, values) =
                timed(&mut ns[12 + j], || planning::rank(model, &observed, fixed));
            indices[j] = winner;
            out.push(winner as u8);
            for v in values {
                out.extend(v.to_le_bytes());
            }
        }
        if blind {
            let mut queries = [[0u8; TEST]; 11];
            let mut q = [[[0f32; 3]; TEST]; 8];
            let mut equal = [0u8; 8];
            for i in 0..11 {
                let j = (offset + i) % 11;
                queries[j] = timed(&mut ns[21 + j], || {
                    if j < 8 {
                        q[j] = std::array::from_fn(|k| scores(models[j], TRAIN + k));
                        q[j].map(|v| choose(v, &mut equal[j]))
                    } else {
                        std::array::from_fn(|k| plans.act(j - 8, k, task::midpoint(k), true))
                    }
                });
            }
            out.extend(queries.iter().flatten());
            out.extend(equal);
            for j in 0..2 {
                ns[32 + j] = ns[21 + indices[j]];
            }
            if !self.witness.is_empty() {
                for v in q.into_iter().flatten().flatten() {
                    out.extend(v.to_le_bytes());
                }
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
    let args: Vec<u64> = std::env::args()
        .skip(1)
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(args.len(), 12);
    let seeds: [u64; 5] = args[..5].try_into().unwrap();
    assert!((0..5).all(|k| !seeds[..k].contains(&seeds[k])));
    assert!(
        args[5] < 2
            && (1..=3).contains(&args[6])
            && args[7..10].iter().all(|&x| x < 2)
            && args[10..].iter().all(|&x| x < 7)
    );
    let mut out = b"MSK\x01".to_vec();
    for &arg in &args {
        out.extend(arg.to_le_bytes());
    }
    let xs = task::support(seeds[2]);
    task::ANCHORS.set(xs).unwrap();
    let mut clock = [0; 3];
    let generator = timed(&mut clock[0], || {
        sampling::Generator::new(xs, seeds, args[6] as usize, args[5] == 1, args[7] == 1)
    });
    generator.describe(&mut out);
    let mut learner = timed(&mut clock[2], || Learner::new(seeds[1], loss::Loss::Masked));
    let mut data = [(0., 0, 0); 90];
    let mut histories = [336, 672].map(History::new);
    for step in 0..672 {
        let row = timed(&mut clock[0], || generator.sample(step));
        timed(&mut clock[1], || sampling::accumulate(&mut data, &row));
        timed(&mut clock[2], || learner.advance(&row));
        for (j, h) in histories.iter_mut().enumerate() {
            if step >= h.end {
                continue;
            }
            h.observe(&learner, args[9] == 1);
            if learner.step == h.end {
                h.ns[..3].copy_from_slice(&clock);
                h.emit(
                    &learner.online,
                    &data,
                    args[10 + j] as usize,
                    args[8] == 1,
                    ((seeds[2] >> 1) % 11) as usize,
                    &mut out,
                );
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

#[test]
fn zero_gradient_for_missing_actions() {
    let q = [-30., 5., 10.];
    let missing = f64::NEG_INFINITY;
    let (m, g) = loss::Loss::Masked.gradient(q, [missing, 4.5, missing], &mut [], 0);
    assert_eq!(g, [0., 1.5, 0.]);
    assert_eq!(m.objective, 0.375);
}
