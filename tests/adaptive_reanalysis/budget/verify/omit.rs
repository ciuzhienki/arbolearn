//! Preregistered test of a single paired episode's influence on policy selection.
//!
//! Freeze the original 8- and 128-visit policies. Use pilot `510000..510064` and confirmation panels `8920000..8920256` and `8921000..8921256` separately on Lake, Cliff, and Contracts. Replay 54, 55, 837, 8910, and 8911 only for diagnosis. Keep all failed and unchanged fits. No task tuning.
//!
//! Use the two original blocks of 64 independent scenarios in the real task. Each scenario supplies a single paired return difference d, even on repeated visits to the reset state. Use the original pooled decision only if the mean after removing the largest d is also strictly positive. A single positive outlier cannot force a switch. This can discard a genuine rare gain. It provides no confidence guarantee.
//!
//! Read all three rules on the same paths. Also report the steps that the original two-positive-block rule would save. Separate skipped verification, all-zero differences, cancellation within two zero blocks, and cancellation between blocks. Revisited roots and action disagreements are diagnostics only.
//!
//! After freezing all choices, evaluate Delta = J128 - J8 from reset on the true task at 512 decisions with gamma = 0.9 and the task discounts. Primary endpoint per fit is the change in regret against the better frozen policy relative to the original pooled choice. Report the paired mean and standard error by panel and task. Increased regret on any confirmation panel precludes a claim of general benefit even if fewer switches caused harm.

use super::super::{TASKS, Task, Trial, freeze};
use super::{Block, GAMMA, Mdp, PAIRS, Policy, Result, STEPS, block_seeds, decide, paired_with};
use arbolearn::root::BranchSamples;

#[path = "omit/checks.rs"]
mod checks;
#[path = "omit/report.rs"]
mod report;

#[derive(Default, Clone, Copy)]
struct Signs {
    positive: usize,
    negative: usize,
    zero: usize,
}

impl Signs {
    fn count(self) -> usize {
        self.positive + self.negative + self.zero
    }
}

// Keep one maximum outside the exact accumulator. Forming sum - max in floating point could lose the difference that decides a close comparison.
#[derive(Default)]
struct Omit {
    largest: Option<f64>,
    others: BranchSamples,
    signs: [Signs; 2],
}

impl Omit {
    fn observe(&mut self, block: usize, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err("non-finite paired gain".into());
        }
        let signs = self.signs.get_mut(block).ok_or("invalid block")?;
        if let Some(largest) = self.largest {
            self.others.observe(value.min(largest))?;
            self.largest = Some(value.max(largest));
        } else {
            self.largest = Some(value);
        }
        if value > 0. {
            signs.positive += 1;
        } else if value < 0. {
            signs.negative += 1;
        } else {
            signs.zero += 1;
        }
        Ok(())
    }

    fn remaining_mean(&self) -> Result<Option<f64>> {
        if self.others.visits() == 0 {
            return Ok(None);
        }
        Ok(Some(self.others.branch(())?.value))
    }

    fn select(&self, raw: bool) -> Result<(bool, Option<f64>)> {
        let remaining = self.remaining_mean()?;
        Ok((raw && remaining.is_some_and(|v| v > 0.), remaining))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tie {
    None,
    Skipped,
    Unreached,
    EqualReturns,
    Within,
    Across,
}

impl Tie {
    fn classify([a, b]: [f64; 2], signs: [Signs; 2], different: usize) -> Self {
        if a + b != 0. {
            Self::None
        } else if a != 0. || b != 0. {
            Self::Across
        } else if signs.iter().any(|s| s.positive + s.negative > 0) {
            Self::Within
        } else if signs.iter().all(|s| s.count() == 0) {
            Self::Skipped
        } else if different == 0 {
            Self::Unreached
        } else {
            Self::EqualReturns
        }
    }
}

#[derive(Default)]
struct Visits {
    draws: usize,
    continuations: usize,
    revisits: usize,
    different: usize,
}

struct Readout {
    blocks: [Block; 2],
    signs: [Signs; 2],
    visits: Visits,
    tie: Tie,
    largest: Option<f64>,
    remaining: Option<f64>,
    raw: bool,
    both: bool,
    omit: bool,
    saved_steps: usize,
}

fn verify(world: &Mdp, [old, new]: [&Policy; 2], seed: u64, payments: bool) -> Result<Readout> {
    let mut visits = Visits::default();
    let mut evidence = Omit::default();
    let root = world.start();
    let differs = |state: usize| old.get(state) != new.get(state);
    let readings = paired_with(
        world,
        [old, new],
        payments,
        block_seeds(seed),
        |draw| {
            visits.draws += 1;
            if draw.keep && draw.step < STEPS {
                visits.continuations += 1;
                visits.revisits += usize::from(draw.next == root);
                visits.different += usize::from(differs(draw.next));
            }
            Ok(0.)
        },
        |block, difference| evidence.observe(block, difference),
    )?;
    let blocks = readings.map(|r| r.raw);
    let [_, _, _, _, raw, both] = decide(old != new, [[Block::default(); 2], blocks]).choices;
    let pairs: usize = evidence.signs.iter().map(|s| s.count()).sum();
    if differs(root) {
        visits.different += 2 * pairs;
    }
    // Every complete episode starts at the reset state. Only continuations can count as revisits. Neither counter adds a validation sample.
    assert_eq!(2 * pairs + visits.continuations, raw.real_steps);
    let expected = if old == new { 0 } else { PAIRS as usize };
    assert!(evidence.signs.iter().all(|s| s.count() == expected));
    assert!(blocks.iter().all(|b| b.steps <= 2 * expected * STEPS));
    let (omit, remaining) = evidence.select(raw.accept)?;
    let tie = Tie::classify(blocks.map(|b| b.gain), evidence.signs, visits.different);
    Ok(Readout {
        blocks,
        signs: evidence.signs,
        visits,
        tie,
        largest: evidence.largest,
        remaining,
        raw: raw.accept,
        both: both.accept,
        omit,
        saved_steps: raw.real_steps - both.real_steps,
    })
}

struct Fit {
    seed: u64,
    changed: usize,
    roots: usize,
    recurrent: [usize; 2],
    choice: Readout,
    baseline: f64,
    candidate: f64,
}

impl Fit {
    fn delta(&self) -> f64 {
        self.candidate - self.baseline
    }

    fn regret(&self, switch: bool) -> f64 {
        let delta = self.delta();
        if switch {
            (-delta).max(0.)
        } else {
            delta.max(0.)
        }
    }

    fn avoided(&self) -> f64 {
        if self.choice.raw && !self.choice.omit {
            (-self.delta()).max(0.)
        } else {
            0.
        }
    }

    fn forgone(&self) -> f64 {
        if self.choice.raw && !self.choice.omit {
            self.delta().max(0.)
        } else {
            0.
        }
    }
}

#[path = "omit/held.rs"]
mod held;

// The reviewer receives the sampled evidence, frozen policies, and fitted dynamics. The true model and its labels stay outside that interface.
fn before_labels<T>(
    task: Task,
    seed: u64,
    trust: f64,
    trial: Trial,
    review: impl FnOnce(&Readout, [&Policy; 2], &Mdp) -> Result<T>,
) -> Result<(Fit, T)> {
    let [old, new] = freeze(&trial, trust)?;
    let changed = old.changes(&new);
    let choice = verify(
        &trial.task,
        [&old.policy, &new.policy],
        seed,
        task == Task::Contracts,
    )?;
    assert!(!choice.omit || choice.raw);
    assert_eq!(choice.tie == Tie::Skipped, changed == 0);
    let decision = review(&choice, [&old.policy, &new.policy], &trial.fitted)?;
    let [baseline, candidate] = super::reset_values(&trial.task, [&old.policy, &new.policy])?;
    let fit = Fit {
        seed,
        changed,
        roots: old.work.initial_rows,
        recurrent: [old.work.recurrent_rows, new.work.recurrent_rows],
        choice,
        baseline,
        candidate,
    };
    Ok((fit, decision))
}

fn run(task: Task, seed: u64, trust: f64) -> Result<Fit> {
    before_labels(task, seed, trust, task.trial(seed)?, |_, _, _| Ok(())).map(|(fit, ())| fit)
}

fn panels(ranges: &[(&str, u64, u64)]) -> Result<()> {
    report::headers();
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for &(panel, start, n) in ranges {
            let mut rows = Vec::new();
            for seed in start..start + n {
                let fit = run(task, seed, trust)?;
                checks::historical(task, &fit);
                report::record(panel, task, &fit);
                rows.push(fit);
            }
            report::summary(panel, task, &rows);
        }
    }
    Ok(())
}

#[test]
#[ignore = "two predeclared confirmation panels for paired omission"]
fn paired_omit_fresh() -> Result<()> {
    panels(&[("8920", 8_920_000, 256), ("8921", 8_921_000, 256)])
}

#[test]
#[ignore = "all 3,168 historical fits, including every loss and missed gain"]
fn paired_omit_history() -> Result<()> {
    panels(&[
        ("54", 540_000, 256),
        ("55", 550_000, 256),
        ("837", 8_370_000, 32),
        ("8910", 8_910_000, 256),
        ("8911", 8_911_000, 256),
    ])
}
