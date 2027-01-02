//! Freeze the search rule before calibrating the stop on a new panel.

use super::{
    CAP, READS, RISK, Result, SMALL,
    audit::{Intervention, Read, Run},
    tasks::{Task, Trial},
    winner,
};
use arbolearn::sampled::{HalvingBudget, HalvingRoot};
use arbolearn_validation::{SearchCalibration, SearchGuard, SearchReading, SearchReview};
use std::num::NonZeroU32;

pub(super) struct Plan {
    pub trust: f64,
    pub guard: SearchGuard,
    pub proxy: SearchGuard,
    pub price: f64,
    pub paired_price: f64,
    pub calibration_calls: usize,
}

pub(super) struct Depths {
    pub action: (NonZeroU32, usize),
    pub gap: (NonZeroU32, usize),
}

pub(super) struct Decision {
    pub reading: SearchReading,
    pub stop: Read,
    pub review: SearchReview,
}

// The mean squared error of all distinct ordered gaps, in one pass after centring. Both profiles have exactly the same candidate actions.
pub(super) fn gap_loss(values: &[f64], labels: &[f64]) -> Result<f64> {
    if values.len() < 2 || values.len() != labels.len() {
        return Err("invalid gap profile".into());
    }
    let errors = values.iter().zip(labels).map(|(x, y)| x - y);
    let center = errors.clone().sum::<f64>() / values.len() as f64;
    Ok(2. * errors.map(|d| (d - center).powi(2)).sum::<f64>() / (values.len() - 1) as f64)
}

// A sampled MCTS root chooses a depth for a discrete MCTS controller.
// Each draw is a whole validation problem, shared by the surviving depths.
fn select_depth(task: Task, trust: f64, gaps: bool) -> Result<(NonZeroU32, usize)> {
    let limits = (0..=CAP.ilog2())
        .filter_map(|e| NonZeroU32::new(1 << e))
        .collect();
    let budget = HalvingBudget {
        episodes: 256,
        initial_rounds: 1,
        finalists: 1,
    };
    let mut root = HalvingRoot::new(limits, 511000, budget)?;
    let mut problems = Vec::new();
    let mut calls = 0;
    while let Some(request) = root.next_request() {
        let &depth = root.actions().get(request.slot).ok_or("unknown limit")?;
        // We only use the selected depth. Each trial has its own seed.
        if root.sole_survivor_slot() == Some(request.slot) {
            return Ok((depth, calls));
        }
        let first = request.first as usize;
        let returns = (first..first + request.episodes).map(|i| -> Result<_> {
            if i == problems.len() {
                problems.push(task.trial(511000 + i as u64)?);
            }
            let t = problems.get(i).ok_or("skipped validation root")?;
            let mut run = t.start(
                trust,
                CAP,
                Intervention {
                    depth: Some(depth),
                    ..Default::default()
                },
            )?;
            run.advance(CAP)?;
            calls += run.evaluations();
            Ok(if gaps {
                -gap_loss(&run.values()?, &t.verifier)?
            } else {
                *t.verifier.get(run.action()?).ok_or("invalid label")?
            })
        });
        root.try_submit(request, returns)?;
    }
    let result = root.finish().ok_or("incomplete selection")?;
    let best = result.best_paired_slot()?;
    Ok((
        result
            .root()
            .policy
            .get(best)
            .ok_or("invalid depth")?
            .action,
        calls,
    ))
}

impl Plan {
    pub fn fit(task: Task) -> Result<Self> {
        let trust = task.trust(510000..510064)?;
        let mut calibration_calls = 0;
        let mut exact = SearchCalibration::new(RISK)?;
        let mut proxy = SearchCalibration::new(RISK)?;
        let mut opportunity = 0.;
        let mut realized = 0.;
        let seeds = 520000..520127;
        let count = seeds.end - seeds.start;
        for seed in seeds {
            let t = task.trial(seed)?;
            let trace = t
                .start(trust, CAP, Intervention::default())?
                .trace(|_| Ok(false))?;
            let forecasts = trace.iter().map(|r| r.values.as_slice());
            exact.observe(&t.truth, forecasts.clone())?;
            proxy.observe(&t.verifier, forecasts)?;
            let first = trace.first().ok_or("empty trace")?.played;
            let end = trace.last().ok_or("empty trace")?;
            let last = end.played;
            calibration_calls += end.evaluations;
            let value = |a: usize| t.verifier.get(a).copied().ok_or("invalid label");
            opportunity += winner(&t.verifier)?.1 - value(first)?;
            // Compare the two recommendations on the same verifier.
            // Keep negative observations until after averaging.
            realized += value(last)? - value(first)?;
        }
        let price = opportunity / count as f64 / f64::from(CAP - SMALL);
        let paired_price = realized / count as f64 / f64::from(CAP - SMALL);
        Ok(Self {
            trust,
            guard: exact.finish()?,
            proxy: proxy.finish()?,
            price,
            paired_price,
            calibration_calls,
        })
    }

    // Separate controllers. Never run the depth tournaments just to calibrate an unrestricted search or to price a visit.
    pub fn depths(&self, task: Task) -> Result<Depths> {
        Ok(Depths {
            action: select_depth(task, self.trust, false)?,
            gap: select_depth(task, self.trust, true)?,
        })
    }

    pub fn prices(&self) -> [(&'static str, f64); 3] {
        [
            ("ceiling", self.price),
            ("paired", self.paired_price.max(0.)),
            ("zero", 0.),
        ]
    }

    // Start with the first read of the ongoing tree. Starting a new small search instead can change its shortlist and allocation.
    pub fn decide(&self, t: &Trial, guard: SearchGuard, price: f64) -> Result<Decision> {
        let mut run = t.start(self.trust, CAP, Intervention::default())?;
        Self::review(&mut run, guard, price)
    }

    pub fn affordable(visits: u32, potential: f64, price: f64) -> bool {
        READS
            .into_iter()
            .find(|&n| n > visits)
            .is_none_or(|n| potential <= price * f64::from(n - visits))
    }

    pub fn review(run: &mut Run<'_>, guard: SearchGuard, price: f64) -> Result<Decision> {
        Self::shared_reviewer(run)(guard, price)
    }

    // Each rule starts a new review at the first checkpoint. Extend the shared tree only when a rule needs a later checkpoint.
    pub fn shared_reviewer(run: &mut Run<'_>) -> impl FnMut(SearchGuard, f64) -> Result<Decision> {
        let mut prefix = Vec::new();
        move |guard, price| {
            let mut review = None;
            for (index, visits) in READS.into_iter().enumerate() {
                if prefix.len() == index {
                    prefix.push(run.checkpoint(visits)?);
                }
                let read = prefix.get(index).ok_or("missing checkpoint")?;
                let session = review.get_or_insert_with(|| guard.start(read.played));
                let reading = session.read(read.played, &read.values)?;
                if Self::affordable(visits, reading.potential, price) {
                    return Ok(Decision {
                        reading,
                        stop: read.clone(),
                        review: session.clone(),
                    });
                }
            }
            Err("no final checkpoint".into())
        }
    }
}
