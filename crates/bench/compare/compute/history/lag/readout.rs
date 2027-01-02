//! Keep at most one accumulator per requested average. Read a single model in place.

use super::{
    super::{CpuRun, DecisionLoss, DecisionPlan},
    ErrorResult,
    average::{Average, Rule},
    timed,
};
use crate::MlpWeights;
use serde_json::{Value, json};

const RULES: [Rule; 7] = [
    Rule::Uniform,
    Rule::Ema(0.25),
    Rule::Ema(0.5),
    Rule::Swa(2),
    Rule::Swa(3),
    Rule::Swa(5),
    Rule::Swa(7),
];

pub struct Window {
    end: usize,
    queries: Vec<usize>,
    histories: [Option<Average>; 7],
    scores: Vec<Vec<u32>>,
    updates_ns: u128,
    forward_ns: u128,
}

fn forecast(run: &mut CpuRun<'_>, x: &[f32]) -> ErrorResult<Vec<u32>> {
    let mut bits = Vec::new();
    for batch in x.chunks(30 * 3) {
        bits.extend(run.predict(batch)?.iter().map(|q| q.to_bits()));
    }
    Ok(bits)
}

pub fn date(end: usize, t: usize) -> Option<usize> {
    if t < end / 3 || t > end || !(t - end / 3).is_multiple_of(end / 12) {
        return None;
    }
    Some((t - end / 3) / (end / 12))
}

impl Window {
    pub fn new(end: usize, clock: usize, recipe: &[[usize; 2]]) -> Self {
        let queries: Vec<_> = recipe
            .iter()
            .filter_map(|&[arm, method]| (clock == arm).then_some(method))
            .collect();
        Self {
            end,
            histories: std::array::from_fn(|i| {
                queries.contains(&i).then(|| Average::new(RULES[i], 9))
            }),
            scores: vec![Vec::new(); queries.len()],
            queries,
            updates_ns: 0,
            forward_ns: 0,
        }
    }

    pub fn read(
        &mut self,
        t: usize,
        weights: &MlpWeights,
        run: &mut CpuRun<'_>,
        plan: &DecisionPlan<'_>,
        x: &[f32],
    ) -> ErrorResult<()> {
        let Some(index) = date(self.end, t) else {
            return Ok(());
        };
        timed(&mut self.updates_ns, || -> std::io::Result<()> {
            for avg in self.histories.iter_mut().flatten() {
                avg.push(&weights.data, &[])?;
            }
            Ok(())
        })?;
        for (&id, out) in self.queries.iter().zip(&mut self.scores) {
            if id == 7 + index {
                *out = timed(&mut self.forward_ns, || forecast(run, x))?;
            } else if id < 7 && t == self.end {
                *out = timed(&mut self.forward_ns, || {
                    let mut w = weights.clone();
                    w.data.copy_from_slice(
                        self.histories[id]
                            .as_ref()
                            .and_then(Average::weights)
                            .ok_or("empty inference average")?,
                    );
                    forecast(&mut plan.start(&w, DecisionLoss::Huber)?, x)
                })?;
            }
        }
        Ok(())
    }

    pub fn finish(&self, n: usize) -> (Value, Value) {
        assert!(self.scores.iter().all(|r| r.len() == n));
        (
            json!(self.scores),
            json!([self.updates_ns, self.forward_ns]),
        )
    }
}
