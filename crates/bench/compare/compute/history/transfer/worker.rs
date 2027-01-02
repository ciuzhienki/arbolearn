//! Retain only the selected single checkpoint and two averages outside development and witness fits.
// usage: worker {dispatch|reserve} {dev|validation|blind} {run|audit} C1 F1 C2 F2

// These frozen modules also support other objectives, tasks, and recovery checks.
#[allow(dead_code)]
#[path = "../average.rs"]
mod average;
#[allow(dead_code)]
#[path = "../learn.rs"]
mod learn;
#[path = "../loss.rs"]
mod loss;
#[allow(dead_code)]
#[path = "../task.rs"]
mod task;
#[cfg(test)]
mod tests;

use average::{Average, Rule};
use learn::{Learner, Model, scores};
use std::io::{self, Read, Write};
use std::time::{Duration, Instant};
use task::{ACTIONS, GAMMA, Sample, TRAIN, Task};

const FIXED: [Rule; 6] = [
    Rule::Ema(0.25),
    Rule::Ema(0.5),
    Rule::Swa(2),
    Rule::Swa(3),
    Rule::Swa(5),
    Rule::Swa(7),
];
const BUDGETS: [usize; 2] = [336, 672];
type Batch = [[Sample; ACTIONS]; TRAIN];

#[derive(Default)]
struct Costs {
    train: Duration,
    sample: Duration,
    rank: Duration,
    extra: Duration,
    predict: Duration,
}

struct Extended {
    mean: Average,
    witness: Option<Vec<Model>>,
    next: usize,
}

impl Extended {
    fn observe(&mut self, model: &Model) -> io::Result<()> {
        self.mean.push(model, &[])?;
        self.next += 1;
        if let Some(models) = &mut self.witness {
            models.push(*model);
        }
        Ok(())
    }
}

fn action(q: [f32; ACTIONS]) -> usize {
    assert!(q.iter().all(|x| x.is_finite()));
    (1..ACTIONS).fold(0, |a, b| if q[b] > q[a] { b } else { a })
}

fn payoff(batch: &Batch, policy: &[usize; TRAIN]) -> f64 {
    let mut returns = [0.; TRAIN];
    for i in (0..TRAIN).rev() {
        let sample = batch[i][policy[i]];
        returns[i] = sample.reward + sample.next.map_or(0., |j| GAMMA * returns[j]);
    }
    returns.iter().sum::<f64>() / TRAIN as f64
}

fn choose(values: &[f64]) -> usize {
    let best = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    values.iter().position(|v| best - v <= 1e-10).unwrap()
}

struct History {
    budget: usize,
    single: usize,
    means: Vec<Average>,
    snapshots: Vec<Model>,
    complete: bool,
    extra: Option<Extended>,
}

impl History {
    fn new(budget: usize, single: usize, fixed: usize, dev: bool, audit: bool) -> Self {
        let rules = if dev {
            &FIXED[..]
        } else {
            &FIXED[fixed..=fixed]
        };
        let means = std::iter::once(Rule::Uniform)
            .chain(rules.iter().copied())
            .map(|r| Average::new(r, 9))
            .collect();
        Self {
            budget,
            single,
            means,
            snapshots: Vec::new(),
            complete: dev || audit,
            extra: (!dev).then(|| Extended {
                mean: Average::new(Rule::Uniform, 9),
                witness: audit.then(Vec::new),
                next: 4,
            }),
        }
    }

    fn update(
        &mut self,
        learner: &Learner,
        batches: &[Batch; 7],
        costs: &mut Costs,
    ) -> io::Result<()> {
        let stride = self.budget / 12;
        let step = learner.step;
        if (4 * stride..=self.budget).contains(&step) && step.is_multiple_of(stride) {
            for mean in &mut self.means {
                mean.push(&learner.online, &[])?;
            }
            if self.complete || step == (4 + self.single) * stride {
                self.snapshots.push(learner.online);
            }
        }
        if let Some(extra) = &mut self.extra {
            if step == self.budget {
                // The original trajectory continues from the unchanged learner for the longer budget.
                let start = Instant::now();
                let mut branch = learner.clone();
                for batch in batches {
                    branch.advance(batch);
                }
                assert_eq!(extra.next, 12);
                extra.observe(&branch.online)?;
                costs.extra += start.elapsed();
            } else if step < self.budget && step == (self.budget + 7) * extra.next / 12 {
                let start = Instant::now();
                extra.observe(&learner.online)?;
                costs.extra += start.elapsed();
            }
        }
        Ok(())
    }

    fn record(
        self,
        batches: &[Batch; 7],
        dev: bool,
        audit: bool,
        rows: usize,
        out: &mut impl Write,
        costs: &mut Costs,
    ) -> io::Result<()> {
        let singles = if dev {
            &self.snapshots[..]
        } else if audit {
            &self.snapshots[self.single..=self.single]
        } else {
            &self.snapshots[..]
        };
        let models = self
            .means
            .iter()
            .map(|m| <&Model>::try_from(m.weights().unwrap()).unwrap())
            .chain(singles);
        let mut means = Vec::new();
        for model in models {
            let start = Instant::now();
            let predictions: [_; TRAIN] = std::array::from_fn(|i| scores(model, i));
            let policy = predictions.map(action);
            let observations = batches.each_ref().map(|batch| payoff(batch, &policy));
            means.push(observations.iter().sum::<f64>() / 7.);
            costs.rank += start.elapsed();
            let start = Instant::now();
            for q in predictions
                .into_iter()
                .chain((TRAIN..rows).map(|i| scores(model, i)))
                .flatten()
            {
                out.write_all(&q.to_le_bytes())?;
            }
            for v in observations {
                out.write_all(&v.to_le_bytes())?;
            }
            costs.predict += start.elapsed();
        }
        let start = Instant::now();
        let selected = choose(&means);
        costs.rank += start.elapsed();
        let start = Instant::now();
        out.write_all(&[selected as u8])?;
        if audit {
            assert_eq!(self.snapshots.len(), 9);
            for w in self.snapshots.into_iter().flatten() {
                out.write_all(&w.to_le_bytes())?;
            }
        }
        if let Some(extra) = self.extra {
            assert_eq!(extra.next, 13);
            let model: &Model = extra.mean.weights().unwrap().try_into().unwrap();
            for q in (0..rows).flat_map(|i| scores(model, i)) {
                out.write_all(&q.to_le_bytes())?;
            }
            if let Some(models) = extra.witness {
                assert_eq!(models.len(), 9);
                for w in models.into_iter().flatten() {
                    out.write_all(&w.to_le_bytes())?;
                }
            }
        }
        costs.predict += start.elapsed();
        Ok(())
    }
}

fn main() -> io::Result<()> {
    let usage = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: worker {dispatch|reserve} {dev|validation|blind} {run|audit} C1 F1 C2 F2",
        )
    };
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [name, phase, mode, c1, f1, c2, f2] = args.as_slice() else {
        return Err(usage());
    };
    let task = match name.as_str() {
        "dispatch" => Task::Dispatch,
        "reserve" => Task::Reserve,
        _ => return Err(usage()),
    };
    let (dev, rows) = match phase.as_str() {
        "dev" => (true, TRAIN),
        "validation" => (false, TRAIN),
        "blind" => (false, 54),
        _ => return Err(usage()),
    };
    let audit = match mode.as_str() {
        "audit" => true,
        "run" => false,
        _ => return Err(usage()),
    };
    let index = |s: &str, n: usize| s.parse::<usize>().ok().filter(|&k| k < n).ok_or_else(usage);
    let selected = [index(c1, 9)?, index(f1, 6)?, index(c2, 9)?, index(f2, 6)?];
    let mut bytes = [0u8; 16 * 8];
    io::stdin().read_exact(&mut bytes)?;
    let seeds = bytes.as_chunks::<8>().0;
    let replay = u64::from_le_bytes(seeds[0]);
    let start = Instant::now();
    let samples: [[_; 7]; 2] = std::array::from_fn(|i| {
        std::array::from_fn(|j| task.batch(u64::from_le_bytes(seeds[2 + 7 * i + j]), 0))
    });
    let mut costs = Costs {
        sample: start.elapsed(),
        ..Default::default()
    };
    let start = Instant::now();
    let mut learner = Learner::new(u64::from_le_bytes(seeds[1]), loss::LOSSES[0]);
    let mut streams = BUDGETS.map(|t| {
        let i = if t == 336 { 0 } else { 2 };
        History::new(t, selected[i], selected[i + 1], dev, audit)
    });
    while learner.step < BUDGETS[1] {
        learner.advance(&task.batch(replay, learner.step));
        for (stream, batches) in streams.iter_mut().zip(&samples) {
            stream.update(&learner, batches, &mut costs)?;
        }
    }
    costs.train = start.elapsed() - costs.extra;
    let mut out = Vec::new();
    out.write_all(b"XFR\x01")?;
    out.write_all(&[task as u8, rows as u8, audit as u8, dev as u8])?;
    out.write_all(&selected.map(|v| v as u8))?;
    out.write_all(&bytes)?;
    for (stream, batches) in streams.into_iter().zip(&samples) {
        stream.record(batches, dev, audit, rows, &mut out, &mut costs)?;
    }
    eprintln!(
        "{} {} {} {} {}",
        costs.train.as_nanos(),
        costs.sample.as_nanos(),
        costs.rank.as_nanos(),
        costs.extra.as_nanos(),
        costs.predict.as_nanos()
    );
    io::stdout().lock().write_all(&out)
}
