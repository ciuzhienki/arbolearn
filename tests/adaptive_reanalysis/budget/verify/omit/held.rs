//! Preregistered test of a verifier when every observed pair has equal returns.
//!
//! Freeze the 8- and 128-visit policies, pilot `510000..510064`, and the original two blocks of 64 real pairs. Confirmation uses `8930000..8930256` and `8931000..8931256` separately on Lake, Cliff, and Contracts. Panels 54, 55, 837, 8910, 8911, 8920, and 8921 are diagnostic only. Keep every loss and missed gain.
//!
//! Keep the raw decision unless distinct policies produced 128 zero differences (`Unreached` or `EqualReturns`). In those cases switch only if the third independent model gives the entire 128-visit policy a higher return from reset. Use 512 decisions, gamma = 0.9, and task discounts for every policy comparison. Never use the optimal continuation at the sampled root.
//!
//! After locking the choice, evaluate the same trigger on the search model and on two new blocks of verifier simulations with seed bit 62 flipped. Record separately the error of sampling the verifier and its error against the true task. Count first real blocks with only zero differences that later showed a nonzero difference. Neither diagnostic changes any choice.
//!
//! Reveal true Delta = J128 - J8 only after all rules are fixed. Primary endpoint is paired regret change versus raw across all fits, including unchanged policies. It equals minus Delta on new switches and zero otherwise. Increased regret on any confirmation task and panel rules out a general benefit. Report paired standard errors, losses, recovered gains, and model evaluation costs.

use super::super::super::tasks::SAMPLES;
use super::{
    Block, Fit, GAMMA, Mdp, PAIRS, Policy, Readout, Result, STEPS, TASKS, Task, Tie, before_labels,
    block_seeds, paired_with,
};

#[path = "held/checks.rs"]
mod checks;
#[path = "held/report.rs"]
mod report;
#[path = "held/split.rs"]
mod split;

// Price the existing independent fit separately from the cost of consulting it.
// The contract task samples payments only on the selected branches.
fn observations(task: Task, model: &Mdp) -> usize {
    let rows = if task == Task::Contracts {
        model.actions()
    } else {
        (0..model.states())
            .filter_map(|s| model.legal(s))
            .map(<[_]>::len)
            .sum()
    };
    rows * SAMPLES as usize
}

#[derive(Clone, Copy)]
struct Estimate {
    delta: f64,
    rows_cap: usize,
    live_cap: usize,
    outcomes_cap: usize,
}

// Evaluate both frozen policies from reset. Each evaluation can stop early at an exact fixed point, so count caps separately from the call count.
fn estimate(model: &Mdp, [old, new]: [&Policy; 2]) -> Result<Estimate> {
    let [baseline, candidate] = super::super::reset_values(model, [old, new])?;
    let delta = candidate - baseline;
    let mut live = 0;
    let mut branches = 0;
    for policy in [old, new] {
        for (state, &action) in policy.iter().enumerate() {
            if let Some(a) = action {
                live += 1;
                branches += model
                    .outcomes(state, a)
                    .ok_or("missing policy action")?
                    .len();
            }
        }
    }
    Ok(Estimate {
        delta,
        rows_cap: 2 * STEPS * model.states(),
        live_cap: STEPS * live,
        outcomes_cap: STEPS * branches,
    })
}

fn choose(
    raw: bool,
    tie: Tie,
    policies: [&Policy; 2],
    verifier: &Mdp,
) -> Result<(bool, Option<Estimate>)> {
    if !matches!(tie, Tie::Unreached | Tie::EqualReturns) {
        return Ok((raw, None));
    }
    let held = estimate(verifier, policies)?;
    Ok((held.delta > 0., Some(held)))
}

struct Diagnostic {
    held: Estimate,
    fitted: Estimate,
    sample: [Block; 2],
    events: usize,
    draws: usize,
}

impl Diagnostic {
    fn sampled(&self) -> f64 {
        let [a, b] = self.sample;
        (a.gain + b.gain) / 2.
    }

    fn steps(&self) -> usize {
        self.sample.iter().map(|b| b.steps).sum()
    }
}

// Keep both extra comparisons outside the decision function. Bit 63 already separates validation from training. Bit 62 separates this replay from real validation.
fn diagnose(
    held: Estimate,
    task: Task,
    seed: u64,
    policies: [&Policy; 2],
    verifier: &Mdp,
    search_model: &Mdp,
) -> Result<Diagnostic> {
    let fitted = estimate(search_model, policies)?;
    let mut events = 0;
    let mut draws = 0;
    let sample = paired_with(
        verifier,
        policies,
        task == Task::Contracts,
        block_seeds(seed ^ (1 << 62)),
        |_| {
            draws += 1;
            Ok(0.)
        },
        |_, difference| {
            events += usize::from(difference != 0.);
            Ok(())
        },
    )?
    .map(|r| r.raw);
    Ok(Diagnostic {
        held,
        fitted,
        sample,
        events,
        draws,
    })
}

struct Row {
    fit: Fit,
    switched: bool,
    diagnostic: Option<Diagnostic>,
    training: usize,
}

impl Row {
    fn fit_switch(&self) -> bool {
        self.diagnostic
            .as_ref()
            .map_or(self.fit.choice.raw, |d| d.fitted.delta > 0.)
    }

    fn sampled_switch(&self) -> bool {
        self.diagnostic
            .as_ref()
            .map_or(self.fit.choice.raw, |d| d.sampled() > 0.)
    }

    fn extra_gain(&self) -> f64 {
        if self.switched && !self.fit.choice.raw {
            self.fit.delta()
        } else {
            0.
        }
    }

    fn real_events(&self) -> [usize; 2] {
        self.fit.choice.signs.map(|s| s.positive + s.negative)
    }

    fn first_silent(&self) -> bool {
        let [first, _] = self.fit.choice.signs;
        first.zero == PAIRS as usize
    }
}

fn run(task: Task, seed: u64, trust: f64) -> Result<Row> {
    let (trial, verifier) = task.trial_with_verifier(seed)?;
    let training = observations(task, &verifier);
    let (fit, (switched, diagnostic)) = before_labels(
        task,
        seed,
        trust,
        trial,
        |evidence: &Readout, policies, search_model| {
            let (switched, held) = choose(evidence.raw, evidence.tie, policies, &verifier)?;
            let diagnostic = held
                .map(|reading| diagnose(reading, task, seed, policies, &verifier, search_model))
                .transpose()?;
            Ok((switched, diagnostic))
        },
    )?;
    let row = Row {
        fit,
        switched,
        diagnostic,
        training,
    };
    assert_eq!(
        row.diagnostic.is_some(),
        row.fit.changed > 0 && row.real_events() == [0, 0]
    );
    assert_eq!(
        row.fit.regret(switched) - row.fit.regret(row.fit.choice.raw),
        -row.extra_gain()
    );
    Ok(row)
}

fn panels(ranges: &[(&str, u64, u64)]) -> Result<()> {
    report::headers();
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for &(panel, start, n) in ranges {
            let mut rows = Vec::new();
            for seed in start..start + n {
                let row = run(task, seed, trust)?;
                super::checks::historical(task, &row.fit);
                checks::historical(task, &row);
                report::record(panel, task, &row);
                rows.push(row);
            }
            report::summary(panel, task, &rows);
        }
    }
    Ok(())
}

#[test]
#[ignore = "two predeclared confirmation panels, 1,536 fits"]
fn held_ties_fresh() -> Result<()> {
    panels(&[("8930", 8_930_000, 256), ("8931", 8_931_000, 256)])
}

#[test]
#[ignore = "all 4,704 historical fits before the confirmation panels"]
fn held_ties_history() -> Result<()> {
    panels(&[
        ("54", 540_000, 256),
        ("55", 550_000, 256),
        ("837", 8_370_000, 32),
        ("8910", 8_910_000, 256),
        ("8911", 8_911_000, 256),
        ("8920", 8_920_000, 256),
        ("8921", 8_921_000, 256),
    ])
}
