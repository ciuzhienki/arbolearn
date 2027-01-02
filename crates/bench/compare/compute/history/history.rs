//! CPU training worker. The analysis reconstructs policies and exact returns independently from the stored scores.
// usage: history TASK REPLAY INITIAL {train|all} {run|audit}

mod average;
mod learn;
mod loss;
mod task;
#[cfg(test)]
mod tests;

use average::{Average, Rule};
use learn::{Learner, Model, PERIOD, scores};
use loss::{LOSSES, Loss, Metrics};
use std::io::{self, Write};
use task::{STATES, TRAIN, Task};

const BUDGETS: [usize; 2] = [336, 672];
const CHECKPOINTS: usize = 9;
const RULES: [Rule; 11] = [
    Rule::Uniform,
    Rule::Ema(0.25),
    Rule::Ema(0.5),
    Rule::Swa(2),
    Rule::Swa(3),
    Rule::Swa(5),
    Rule::Swa(7),
    Rule::Stable,
    Rule::Confidence,
    Rule::Neutral,
    Rule::Surprise,
];

struct Stream {
    budget: usize,
    means: [Average; RULES.len()],
    // Retain diagnostic predictions and, for the audit subset only, the weights for independent reconstruction.
    probes: Vec<f64>,
    predictions: Vec<f32>,
    weights: Vec<f64>,
    sums: [f64; 4],
}

impl Stream {
    fn new(budget: usize) -> Self {
        Self {
            budget,
            means: RULES.map(|rule| Average::new(rule, CHECKPOINTS)),
            probes: Vec::new(),
            predictions: Vec::new(),
            weights: Vec::new(),
            sums: [0.; 4],
        }
    }

    fn observe(
        &mut self,
        fit: &Learner,
        metrics: Metrics,
        rows: usize,
        audit: bool,
    ) -> io::Result<()> {
        let step = fit.step;
        if step > self.budget {
            return Ok(());
        }
        self.sums[0] += metrics.common / self.budget as f64;
        self.sums[1] += metrics.objective / self.budget as f64;
        self.sums[2] += metrics.rank_scale / self.budget as f64;
        if step > self.budget - 4 * PERIOD {
            self.sums[3] += metrics.common / (4 * PERIOD) as f64;
        }
        if step >= self.budget / 3 && step.is_multiple_of(self.budget / 12) {
            let probe: Vec<_> = (0..TRAIN)
                .map(|row| scores(&fit.online, row).map(f64::from).to_vec())
                .collect();
            for (rule, mean) in RULES.into_iter().zip(&mut self.means) {
                let incoming = mean.push(&fit.online, &probe)?;
                match rule {
                    Rule::Stable => self.probes.push(mean.mass()),
                    Rule::Confidence | Rule::Surprise => self.probes.push(incoming),
                    _ => (),
                }
            }
            self.predictions
                .extend(probe.iter().flatten().map(|&x| x as f32));
            self.predictions
                .extend((TRAIN..rows).flat_map(|row| scores(&fit.online, row)));
            if audit {
                self.weights.extend(fit.online);
            }
        }
        Ok(())
    }

    fn record(self, rows: usize, out: &mut impl Write) -> io::Result<()> {
        assert_eq!(self.probes.len(), 3 * CHECKPOINTS);
        for x in self.sums.into_iter().chain(self.probes) {
            out.write_all(&x.to_le_bytes())?;
        }
        assert_eq!(self.predictions.len(), rows * task::ACTIONS * CHECKPOINTS);
        for q in self.predictions {
            out.write_all(&q.to_le_bytes())?;
        }
        for mean in self.means {
            let model: &Model = mean.weights().unwrap().try_into().unwrap();
            for q in (0..rows).flat_map(|row| scores(model, row)) {
                out.write_all(&q.to_le_bytes())?;
            }
        }
        for w in self.weights {
            out.write_all(&w.to_le_bytes())?;
        }
        Ok(())
    }
}

// Stop inside a target period after both averaging streams have received multiple checkpoints. The diagnostic log is append-only.
fn interrupt(fit: &mut Learner, streams: &mut [Stream], loss: Loss) -> io::Result<()> {
    let mut bytes = Vec::new();
    fit.write(&mut bytes)?;
    for stream in streams.iter() {
        for mean in &stream.means {
            mean.write(&mut bytes)?;
        }
    }
    let mut input = bytes.as_slice();
    let mut fresh = Learner::new(0, loss);
    fresh.restore(&mut input)?;
    assert_eq!(fresh, *fit);
    *fit = fresh;
    for stream in streams {
        for (rule, mean) in RULES.into_iter().zip(&mut stream.means) {
            let restored = Average::read(&mut input)?;
            restored.validate_for(
                rule,
                CHECKPOINTS,
                stream.probes.len() / 3,
                learn::PARAMS,
                &[task::ACTIONS; TRAIN],
            )?;
            assert_eq!(restored, *mean);
            *mean = restored;
        }
    }
    assert!(input.is_empty());
    Ok(())
}

fn run(
    task: Task,
    replay: u64,
    initial: u64,
    rows: usize,
    audit: bool,
    out: &mut impl Write,
) -> io::Result<()> {
    out.write_all(b"HST\x01")?;
    out.write_all(&replay.to_le_bytes())?;
    out.write_all(&initial.to_le_bytes())?;
    out.write_all(&[task as u8, rows as u8, audit as u8])?;
    for loss in LOSSES {
        let mut fit = Learner::new(initial, loss);
        let mut streams = BUDGETS.map(Stream::new);
        while fit.step < BUDGETS[1] {
            let metrics = fit.advance(&task.batch(replay, fit.step));
            for stream in &mut streams {
                stream.observe(&fit, metrics, rows, audit || loss == Loss::Huber)?;
            }
            if audit && fit.step == 299 {
                interrupt(&mut fit, &mut streams, loss)?;
            }
        }
        for stream in streams {
            stream.record(rows, out)?;
        }
    }
    out.flush()
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [task, replay, initial, scope, mode] = args.as_slice()
        && let (Ok(replay), Ok(initial)) = (replay.parse(), initial.parse())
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
        return run(
            task,
            replay,
            initial,
            rows,
            mode == "audit",
            &mut io::BufWriter::new(io::stdout().lock()),
        );
    }
    eprintln!("usage: history TASK REPLAY INITIAL {{train|all}} {{run|audit}}");
    std::process::exit(2)
}
