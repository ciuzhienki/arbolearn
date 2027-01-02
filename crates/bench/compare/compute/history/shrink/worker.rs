//! Two running parameter vectors and two running score vectors share a single stream of training predictions.
// usage: worker TASK REPLAY INITIAL SHORT LONG {train|all} {run|audit}

#[path = "../average.rs"]
mod average;
#[path = "../learn.rs"]
mod learn;
#[path = "../loss.rs"]
mod loss;
#[path = "../task.rs"]
mod task;
#[cfg(test)]
mod tests;

use average::{Average, Rule};
use learn::{Learner, Model, scores};
use loss::LOSSES;
use std::io::{self, Write};
use task::{ACTIONS, GAMMA, STATES, Sample, TRAIN, Task};

const READS: usize = 9;
const BUDGETS: [usize; 2] = [336, 672];
const SEGMENTS: usize = READS - 2;
const SLOTS: usize = TRAIN * ACTIONS;
type Batch = [[Sample; ACTIONS]; TRAIN];

fn best(q: &[f64], row: usize) -> usize {
    let offset = row * ACTIONS;
    (1..ACTIONS).fold(0, |a, b| if q[offset + b] > q[offset + a] { b } else { a })
}

fn value(sample: Sample, q: &[f64]) -> f64 {
    sample.reward
        + sample
            .next
            .map_or(0., |row| GAMMA * q[row * ACTIONS + best(q, row)])
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Segment {
    count: usize,
    mean: f64,
    m2: f64,
}

impl Segment {
    fn add(&mut self, observation: f64) {
        self.count += 1;
        let delta = observation - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (observation - self.mean);
    }

    fn variance(&self) -> f64 {
        self.m2 / (self.count - 1) as f64
    }
}

fn fraction(mean: f64, variance: f64) -> f64 {
    if mean > 0. {
        mean.powi(2) / (mean.powi(2) + variance)
    } else {
        0.
    }
}

fn fractions(blocks: &[Segment]) -> [f64; 2] {
    let n = blocks.len() as f64;
    let mean = blocks.iter().map(|b| b.mean).sum::<f64>() / n;
    let shifts: Vec<_> = blocks.iter().map(|b| b.mean - mean).collect();
    let base = shifts.iter().map(|x| x * x).sum::<f64>() / (n * (n - 1.));
    let lag = shifts.windows(2).map(|w| w[0] * w[1]).sum::<f64>() / (n * (n - 1.));
    let noise = blocks
        .iter()
        .map(|b| b.variance() / b.count as f64)
        .sum::<f64>()
        / (n * n);
    [
        fraction(mean, base.max(base + lag).max(noise)),
        fraction(mean, base),
    ]
}

#[derive(Clone, Debug, PartialEq)]
struct Stream {
    budget: usize,
    fixed: Rule,
    seen: usize,
    parameters: [Average; 2],
    proxies: [Average; 2],
    frozen: [f64; SLOTS],
    blocks: [Segment; SEGMENTS],
}

impl Stream {
    fn new(budget: usize, fixed: Rule) -> Self {
        let pair = || [Rule::Uniform, fixed].map(|rule| Average::new(rule, READS));
        Self {
            budget,
            fixed,
            seen: 0,
            parameters: pair(),
            proxies: pair(),
            frozen: [0.; SLOTS],
            blocks: [Segment::default(); SEGMENTS],
        }
    }

    // Freeze both selectors and the common continuation before the batch reaches the optimizer.
    fn observe(&mut self, batch: &Batch) {
        if !(2..READS).contains(&self.seen) {
            return;
        }
        let uniform = self.proxies[0].weights().unwrap();
        let Some(fixed) = self.proxies[1].weights() else {
            return;
        };
        let mut difference = 0.;
        for (s, row) in batch.iter().enumerate() {
            let a = best(uniform, s);
            let b = best(fixed, s);
            if a != b {
                difference += value(row[b], &self.frozen) - value(row[a], &self.frozen);
            }
        }
        self.blocks[self.seen - 2].add(difference / TRAIN as f64);
    }

    fn snapshot(
        &mut self,
        fit: &Learner,
        probe: &mut Option<[f64; SLOTS]>,
        witness: Option<&mut Vec<u8>>,
    ) -> io::Result<()> {
        let next = self.budget / 3 + self.seen * (self.budget / 12);
        if self.seen == READS || fit.step != next {
            return Ok(());
        }
        self.frozen = *probe.get_or_insert_with(|| {
            let mut q = [0.; SLOTS];
            for (row, out) in q.as_chunks_mut::<ACTIONS>().0.iter_mut().enumerate() {
                *out = scores(&fit.online, row).map(f64::from);
            }
            q
        });
        for mean in &mut self.parameters {
            mean.push(&fit.online, &[])?;
        }
        for mean in &mut self.proxies {
            mean.push(&self.frozen, &[])?;
        }
        if let Some(bytes) = witness {
            for x in &fit.online {
                bytes.extend(x.to_le_bytes());
            }
            for x in self.frozen {
                bytes.extend((x as f32).to_le_bytes());
            }
        }
        self.seen += 1;
        Ok(())
    }

    fn model(&self, weight: f64) -> Model {
        let a = self.parameters[0].weights().unwrap();
        let b = self.parameters[1].weights().unwrap();
        std::array::from_fn(|i| (1. - weight) * a[i] + weight * b[i])
    }

    fn record(self, out: &mut impl Write, witness: &[u8], rows: usize) -> io::Result<()> {
        assert_eq!(self.seen, READS);
        for mean in &self.parameters {
            for x in mean.weights().unwrap() {
                out.write_all(&x.to_le_bytes())?;
            }
        }
        for mean in &self.proxies {
            for s in 0..TRAIN {
                out.write_all(&[best(mean.weights().unwrap(), s) as u8])?;
            }
        }
        let start = usize::from(self.fixed == Rule::Swa(7));
        let blocks = &self.blocks[start..];
        for segment in blocks {
            assert_eq!(segment.count, self.budget / 12);
            out.write_all(&segment.mean.to_le_bytes())?;
            out.write_all(&segment.variance().to_le_bytes())?;
        }
        let [weight, naive] = fractions(blocks);
        out.write_all(&weight.to_le_bytes())?;
        out.write_all(&naive.to_le_bytes())?;
        if !witness.is_empty() {
            out.write_all(witness)?;
            let model = self.model(weight);
            for q in (0..rows).flat_map(|s| scores(&model, s)) {
                out.write_all(&q.to_le_bytes())?;
            }
        }
        Ok(())
    }

    // Round-trip the online accumulators in the audit runs. Segment statistics and the latest probe remain in memory.
    fn restore_means(&mut self) -> io::Result<()> {
        for (pair, parameters) in [
            (&mut self.parameters, learn::PARAMS),
            (&mut self.proxies, SLOTS),
        ] {
            for (mean, rule) in pair.iter_mut().zip([Rule::Uniform, self.fixed]) {
                let mut bytes = Vec::new();
                mean.write(&mut bytes)?;
                let restored = Average::read(&mut bytes.as_slice())?;
                restored.validate_for(rule, READS, self.seen, parameters, &[])?;
                assert_eq!(*mean, restored);
                *mean = restored;
            }
        }
        Ok(())
    }
}

fn train(
    task: Task,
    replay: u64,
    initial: u64,
    rules: [Rule; 2],
    rows: usize,
    audit: bool,
    out: &mut impl Write,
) -> io::Result<()> {
    out.write_all(b"BLD\x01")?;
    out.write_all(&replay.to_le_bytes())?;
    out.write_all(&initial.to_le_bytes())?;
    out.write_all(&[task as u8, rows as u8, audit as u8])?;
    let mut fit = Learner::new(initial, LOSSES[0]);
    let mut streams: Vec<_> = BUDGETS
        .into_iter()
        .zip(rules)
        .map(|(budget, rule)| Stream::new(budget, rule))
        .collect();
    // Match the Service readout on both source tasks for the transferred development coefficient.
    if task == Task::Dispatch && rows == TRAIN {
        streams.push(Stream::new(BUDGETS[0], Rule::Ema(0.25)));
    }
    let mut witnesses = vec![Vec::new(); streams.len()];
    while fit.step < BUDGETS[1] {
        let batch = task.batch(replay, fit.step);
        for stream in &mut streams {
            stream.observe(&batch);
        }
        fit.advance(&batch);
        let mut probe = None;
        for (stream, data) in streams.iter_mut().zip(&mut witnesses) {
            stream.snapshot(&fit, &mut probe, audit.then_some(data))?;
        }
        if audit && fit.step == 299 {
            let mut bytes = Vec::new();
            fit.write(&mut bytes)?;
            let mut restored = Learner::new(0, LOSSES[0]);
            restored.restore(&mut bytes.as_slice())?;
            assert_eq!(fit, restored);
            fit = restored;
            for stream in &mut streams {
                stream.restore_means()?;
            }
        }
    }
    for (stream, witness) in streams.into_iter().zip(witnesses) {
        stream.record(out, &witness, rows)?;
    }
    out.flush()
}

fn rule(name: &str) -> Option<Rule> {
    match name {
        "swa7" => Some(Rule::Swa(7)),
        "ema25" => Some(Rule::Ema(0.25)),
        _ => None,
    }
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [task, replay, initial, short, long, scope, mode] = args.as_slice()
        && let (Ok(replay), Ok(initial)) = (replay.parse(), initial.parse())
        && let (Some(short), Some(long)) = (rule(short), rule(long))
        && let Some(task) = match task.as_str() {
            "dispatch" => Some(Task::Dispatch),
            "reserve" => Some(Task::Reserve),
            "service" => Some(Task::Service),
            _ => None,
        }
        && matches!(scope.as_str(), "train" | "all")
        && matches!(mode.as_str(), "run" | "audit")
    {
        let rows = if scope == "train" { TRAIN } else { STATES };
        return train(
            task,
            replay,
            initial,
            [short, long],
            rows,
            mode == "audit",
            &mut io::BufWriter::new(io::stdout().lock()),
        );
    }
    eprintln!("usage: worker TASK REPLAY INITIAL SHORT LONG {{train|all}} {{run|audit}}");
    std::process::exit(2)
}
