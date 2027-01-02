//! Preregistered test of a survival control variate in whole-policy validation.
//!
//! Freeze the original 8- and 128-visit policies and their shared search critic. Keep the pilot at `510000..510064`. Use Lake, Cliff, and Contracts separately. Confirmation uses `8910000..8910256` and `8911000..8911256`, fixed before the first run. Replay `540000..540256`, `550000..550256`, and `8370000..8370032` for diagnosis only. Ranges exclude the upper endpoint. No fit or task tuning.
//!
//! For each policy on the same two blocks of 64 real paired episodes as `real-mean`, accumulate raw return and a correction on the same transitions. In pseudocode, W starts at one and d is the task discount.
//!
//! ```text
//! Raw += W * reward
//! IF terminal or d == 0, stop
//! K = original survival draw < gamma
//! IF a successor step fits within 512 decisions
//!     Correction += W * d * (gamma - K) * critic[next]
//! IF K == 0, stop
//! W *= d
//!
//! ```
//!
//! K is independent of the observed transition and the frozen critic. The term has zero conditional mean even for a poor critic. Its variance can increase. Both methods pool the two block means and switch only for a strictly positive 128-minus-8 estimate. Identical policies spend zero.
//!
//! Reveal `Delta = J128 - J8` from reset only after the choices. Both J values use the true task, the same 512 decisions, gamma = 0.9, and task discounts. The primary endpoint per fit is corrected minus raw regret, where regret is `max(Delta, 0) - switch * Delta`. Report paired means and standard errors by task and panel including unchanged fits. Secondary measures are squared error against Delta, accepted losses, missed gains, and their worst seeds. Lower error alone cannot justify adoption. Record every fit and charge shared search rows, real steps, and draws once, plus the critic lookups.

use super::super::{TASKS, Task, freeze};
use super::{Draw, GAMMA, Mdp, PAIRS, Policy, Result, STEPS, block_seeds, paired};

#[path = "control/checks.rs"]
mod checks;
#[path = "control/report.rs"]
mod report;

#[derive(Default)]
struct Ledger {
    steps: [usize; 2],
    draws: usize,
    lookups: usize,
}

impl Ledger {
    fn correction(&mut self, draw: Draw, critic: &[f64]) -> Result<f64> {
        self.draws += 1;
        // Preserve the original last draw, but never supply a continuation beyond the horizon. Include draws that stopped an episode early.
        if draw.step == STEPS {
            return Ok(0.);
        }
        self.lookups += 1;
        let value = *critic.get(draw.next).ok_or("missing successor estimate")?;
        Ok(draw.weight * (GAMMA - f64::from(draw.keep)) * value)
    }
}

#[derive(Clone, Copy)]
struct Estimate {
    blocks: [f64; 2],
    mean: f64,
    switch: bool,
}

impl Estimate {
    fn pooled(blocks: [f64; 2]) -> Result<Self> {
        let [a, b] = blocks;
        let total = a + b;
        if !total.is_finite() {
            return Err("non-finite pooled estimate".into());
        }
        Ok(Self {
            blocks,
            mean: total / 2.,
            switch: total > 0.,
        })
    }
}

fn validate(
    task: &Mdp,
    policies: [&Policy; 2],
    payments: bool,
    seed: u64,
    critic: &[f64],
) -> Result<(Estimate, Estimate, Ledger)> {
    let mut cost = Ledger::default();
    let blocks = paired(task, policies, payments, block_seeds(seed), |draw| {
        cost.correction(draw, critic)
    })?;
    cost.steps = blocks.map(|r| r.raw.steps);
    let raw = Estimate::pooled(blocks.map(|r| r.raw.gain))?;
    let adjusted = Estimate::pooled(blocks.map(|r| r.adjusted))?;
    Ok((raw, adjusted, cost))
}

#[derive(Clone, Copy)]
struct Score {
    estimate: Estimate,
    loss: f64,
    missed: f64,
    squared_error: f64,
}

impl Score {
    fn reveal(estimate: Estimate, delta: f64) -> Self {
        let gain = if estimate.switch { delta } else { 0. };
        Self {
            estimate,
            loss: (-gain).max(0.),
            missed: (delta - gain).max(0.),
            squared_error: (estimate.mean - delta).powi(2),
        }
    }

    fn regret(self) -> f64 {
        self.loss + self.missed
    }
}

struct Fit {
    seed: u64,
    changed: usize,
    roots: usize,
    recurrent: [usize; 2],
    cost: Ledger,
    baseline: f64,
    candidate: f64,
    raw: Score,
    adjusted: Score,
}

fn run(task: Task, seed: u64, trust: f64) -> Result<Fit> {
    let t = task.trial(seed)?;
    let [old, new] = freeze(&t, trust)?;
    let changed = old.changes(&new);
    let (raw, adjusted, cost) = validate(
        &t.task,
        [&old.policy, &new.policy],
        task == Task::Contracts,
        seed,
        &t.critic,
    )?;
    let steps: usize = cost.steps.iter().sum();
    assert!(cost.lookups <= cost.draws && cost.draws <= steps);
    assert!(cost.steps.iter().all(|&n| n <= 2 * PAIRS as usize * STEPS));
    assert!(changed > 0 || (steps == 0 && !raw.switch && !adjusted.switch));

    // Only now price the frozen choices under the true transition law.
    // The infinite-horizon labels for the sampled root are never used.
    let [baseline, candidate] = super::reset_values(&t.task, [&old.policy, &new.policy])?;
    Ok(Fit {
        seed,
        changed,
        roots: old.work.initial_rows,
        recurrent: [old.work.recurrent_rows, new.work.recurrent_rows],
        cost,
        baseline,
        candidate,
        raw: Score::reveal(raw, candidate - baseline),
        adjusted: Score::reveal(adjusted, candidate - baseline),
    })
}

fn panels(ranges: &[(&str, u64, u64)]) -> Result<()> {
    report::headers();
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for &(panel, start, n) in ranges {
            let mut rows = Vec::new();
            for seed in start..start + n {
                let fit = run(task, seed, trust)?;
                // The published harmful switch used two positive blocks.
                if task == Task::Cliff && seed == 550_077 {
                    assert_eq!(fit.raw.estimate.blocks, [0.296875, 0.21875]);
                    assert!(fit.raw.loss > 0.);
                }
                report::record(panel, task, &fit);
                rows.push(fit);
            }
            report::summary(panel, task, &rows);
        }
    }
    Ok(())
}

#[test]
#[ignore = "two frozen confirmation panels, 1,536 paired policy comparisons"]
fn survival_control_fresh() -> Result<()> {
    panels(&[("8910", 8_910_000, 256), ("8911", 8_911_000, 256)])
}

#[test]
#[ignore = "historical failures and all other fits on the original three panels"]
fn survival_control_history() -> Result<()> {
    panels(&[
        ("54", 540_000, 256),
        ("55", 550_000, 256),
        ("837", 8_370_000, 32),
    ])
}
