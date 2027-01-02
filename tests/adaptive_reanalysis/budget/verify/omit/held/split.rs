//! Preregistered at docs/performance/budget/split.md. Keep the original verifier and real stream.
//! Only its positive proposals on all-zero pairs pay for the two additional models.

use super::{
    Estimate, Mdp, Policy, Readout, Result, Row, SAMPLES, Task, before_labels, choose, diagnose,
    estimate, observations,
};
use arbolearn::{rl::mdp::Branch, rng::Rng};

#[path = "split/checks.rs"]
mod checks;
#[path = "split/report.rs"]
mod report;

const _: () = assert!(SAMPLES == 16);

// The grid estimators retain counts as exact binary fractions. Randomly permuting the observed
// multiset restores the law of two disjoint samples. Never draw a replacement from the model.
fn partition(edges: &[Branch], rng: &mut Rng) -> Result<[Vec<Branch>; 2]> {
    let mut observations = Vec::with_capacity(SAMPLES as usize);
    for (index, edge) in edges.iter().enumerate() {
        let count = edge.probability * f64::from(SAMPLES);
        if !(1.0..=f64::from(SAMPLES)).contains(&count) || count.fract() != 0. {
            return Err("verifier row has no exact empirical counts".into());
        }
        observations.extend(std::iter::repeat_n(index, count as usize));
    }
    if observations.len() != SAMPLES as usize {
        return Err("verifier observation count changed".into());
    }
    rng.shuffle(&mut observations);
    let (first, second) = observations.split_at(observations.len() / 2);
    let mut halves = [Vec::new(), Vec::new()];
    for (index, &edge) in edges.iter().enumerate() {
        let mut total = 0;
        for (half, group) in halves.iter_mut().zip([first, second]) {
            let count = group.iter().filter(|&&i| i == index).count();
            total += count;
            if count > 0 {
                half.push(Branch {
                    probability: count as f64 / group.len() as f64,
                    ..edge
                });
            }
        }
        assert_eq!(total as f64, edge.probability * f64::from(SAMPLES));
    }
    Ok(halves)
}

fn halves(model: &Mdp, seed: u64) -> Result<[Mdp; 2]> {
    let mut rng = Rng::new(seed ^ (1 << 61));
    let mut first = Vec::with_capacity(model.states());
    let mut second = Vec::with_capacity(model.states());
    for state in 0..model.states() {
        let mut a = Vec::with_capacity(model.actions());
        let mut b = Vec::with_capacity(model.actions());
        for action in 0..model.actions() {
            let [left, right] = match model.outcomes(state, action) {
                Some(edges) => partition(edges, &mut rng)?,
                None => [Vec::new(), Vec::new()],
            };
            a.push(left);
            b.push(right);
        }
        first.push(a);
        second.push(b);
    }
    Ok([
        Mdp::new(model.start(), first)?,
        Mdp::new(model.start(), second)?,
    ])
}

struct Decision {
    mean: bool,
    split: bool,
    extra: Option<[Estimate; 2]>,
}

impl Decision {
    fn compare([a, b]: [Estimate; 2]) -> Self {
        Self {
            mean: a.delta + b.delta > 0.,
            split: a.delta > 0. && b.delta > 0.,
            extra: Some([a, b]),
        }
    }
}

fn review(
    evidence: &Readout,
    policies: [&Policy; 2],
    verifier: &Mdp,
    seed: u64,
) -> Result<(bool, Option<Estimate>, Decision)> {
    let (switched, held) = choose(evidence.raw, evidence.tie, policies, verifier)?;
    let decision = if held.is_some_and(|h| h.delta > 0.) {
        let [left, right] = halves(verifier, seed)?;
        // The mean and the intersection always see the same two scores, even on rejection.
        Decision::compare([estimate(&left, policies)?, estimate(&right, policies)?])
    } else {
        Decision {
            mean: switched,
            split: switched,
            extra: None,
        }
    };
    Ok((switched, held, decision))
}

fn run(task: Task, seed: u64, trust: f64) -> Result<(Row, Decision)> {
    if task == Task::Contracts {
        return Err("the split requires fixed rewards and empirical transition counts".into());
    }
    let (trial, verifier) = task.trial_with_verifier(seed)?;
    let (fit, (switched, diagnostic, decision)) = before_labels(
        task,
        seed,
        trust,
        trial,
        |evidence, policies, search_model| {
            let (switched, held, decision) = review(evidence, policies, &verifier, seed)?;
            let diagnostic = held
                .map(|reading| diagnose(reading, task, seed, policies, &verifier, search_model))
                .transpose()?;
            Ok((switched, diagnostic, decision))
        },
    )?;
    let row = Row {
        fit,
        switched,
        diagnostic,
        training: observations(task, &verifier),
    };
    let trigger = row.fit.changed > 0 && row.real_events() == [0, 0];
    assert_eq!(row.diagnostic.is_some(), trigger);
    assert_eq!(decision.extra.is_some(), trigger && switched);
    assert!(!decision.split || decision.mean);
    assert!(!decision.mean || switched);
    assert!(!row.fit.choice.raw || decision.split);
    super::super::checks::historical(task, &row.fit);
    super::checks::historical(task, &row);
    Ok((row, decision))
}

fn panels(ranges: &[(&str, u64, u64)]) -> Result<()> {
    super::report::headers();
    report::headers();
    for task in [Task::Lake, Task::Cliff] {
        let trust = task.trust(510_000..510_064)?;
        for &(panel, start, count) in ranges {
            let mut rows = Vec::new();
            let mut decisions = Vec::new();
            for seed in start..start + count {
                let (row, decision) = run(task, seed, trust)
                    .map_err(|e| format!("panel {panel}, task {task:?}, seed {seed}: {e}"))?;
                super::report::record(panel, task, &row);
                report::record(panel, task, &row, &decision);
                rows.push(row);
                decisions.push(decision);
            }
            super::report::summary(panel, task, &rows);
            report::summary(panel, task, &rows, &decisions);
        }
    }
    Ok(())
}

#[test]
#[ignore = "two predeclared grid panels with 1,024 fits"]
fn split_grid_fresh() -> Result<()> {
    panels(&[("8940", 8_940_000, 256), ("8941", 8_941_000, 256)])
}

#[test]
#[ignore = "nine historical grid panels with 4,160 fits"]
fn split_grid_history() -> Result<()> {
    panels(&[
        ("54", 540_000, 256),
        ("55", 550_000, 256),
        ("837", 8_370_000, 32),
        ("8910", 8_910_000, 256),
        ("8911", 8_911_000, 256),
        ("8920", 8_920_000, 256),
        ("8921", 8_921_000, 256),
        ("8930", 8_930_000, 256),
        ("8931", 8_931_000, 256),
    ])
}
