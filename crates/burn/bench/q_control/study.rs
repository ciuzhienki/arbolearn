//! Untimed CPU experiment. `--study DATA_SEED MODEL_SEED` emits one trajectory
//! per task and intervention without changing the ordinary worker protocol.

use super::{Problem, Result, Spec, Task};
use crate::{Method, Prepared, Student, emit};
use arbolearn::{
    rl::{
        Discrete, End, Step, Transition,
        mdp::{Empirical, Mdp, PolicyComparison},
    },
    rng::Rng,
    root::Rule,
};
use serde::Serialize;
use serde_json::{Value, json};

const FIRST: usize = 35;
const LAST: usize = 512;
const CHECKPOINTS: [usize; 3] = [FIRST, 128, LAST];

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
enum Arm {
    Double,
    Dqn,
    Returns,
    Sync,
    Repeat,
    Resample,
}

fn replay(task: Task, seed: u64, arm: Arm) -> Result<Problem> {
    let mut spec = Spec {
        task,
        seed,
        steps: LAST,
        ..Spec::default()
    };
    match arm {
        Arm::Dqn => spec.method = Method::Dqn,
        Arm::Returns => spec.method = Method::Returns,
        Arm::Sync => spec.sync = 1,
        _ => {}
    }
    let mut data = Problem::new(spec)?;
    if matches!(arm, Arm::Repeat | Arm::Resample) {
        let mut rng = Rng::new(seed).fork();
        let (prefix, rest) = data
            .samples
            .split_at_mut_checked(FIRST * spec.batch)
            .ok_or("missing initial replay prefix")?;
        for (sample, &old) in rest.iter_mut().zip(prefix.iter().cycle()) {
            *sample = old;
            if matches!(arm, Arm::Resample) {
                // Hold actions, features and their order fixed. The optimal
                // return label depends only on the state-action pair.
                let step = data.model.sample(old.state, old.action, &mut rng)?;
                sample.next = step.observation.state;
                sample.reward = step.reward as f32;
                sample.discount = (spec.gamma * step.continuation()) as f32;
            }
        }
    }
    Ok(data)
}

// Fit only the prefix already consumed by the optimizer. The sampled
// discounts already include gamma, exactly as in Problem::config.
fn observed(data: &Problem, steps: usize) -> Result<(Mdp, u64)> {
    let mut empirical = Empirical::new(data.input_width(), data.output_width())?;
    let view = |s: usize| {
        data.legal
            .get(s)
            .map(|actions| Discrete::new(s, actions.as_slice()))
            .ok_or("missing replay action mask")
    };
    let count = steps
        .checked_mul(data.spec.batch)
        .ok_or("invalid checkpoint size")?;
    for row in data
        .samples
        .get(..count)
        .ok_or("incomplete replay prefix")?
    {
        let successor = view(row.next)?;
        let end = if successor.actions.is_empty() {
            End::Terminated
        } else {
            End::Continuing
        };
        empirical.observe(&Transition {
            observation: view(row.state)?,
            action: row.action,
            next: Step {
                observation: successor,
                reward: row.reward.into(),
                discount: row.discount.into(),
                end,
            },
            info: (),
        })?;
    }
    let minimum = data
        .legal
        .iter()
        .enumerate()
        .flat_map(|(s, actions)| actions.iter().map(move |&a| (s, a)))
        .map(|(s, a)| empirical.visits(s, a))
        .min()
        .ok_or("no live pairs")?;
    if minimum == 0 {
        return Err("incomplete state-action coverage".into());
    }
    Ok((empirical.snapshot(data.model.start())?, minimum))
}

// Keep the benchmark's shuffled order even when two backed-up actions tie.
fn backup(data: &Problem, model: &Mdp, gamma: f64, leaf: &[f64]) -> Result<Vec<Vec<f64>>> {
    data.live
        .iter()
        .map(|&s| {
            data.legal
                .get(s)
                .ok_or("missing backup action mask")?
                .iter()
                .map(|&a| model.action_value(s, a, gamma, leaf).map_err(Into::into))
                .collect()
        })
        .collect()
}

fn effects(diff: PolicyComparison) -> Result<Value> {
    if diff.residual().abs() > 1e-8 {
        return Err("inconsistent policy difference".into());
    }
    let losses = diff
        .states
        .iter()
        .enumerate()
        .filter(|(_, e)| e.contribution < 0.)
        .map(|(s, e)| (s, e.discounted_visits, e.contribution))
        .collect::<Vec<_>>();
    Ok(json!({"change":diff.change(), "losses":losses}))
}

fn checkpoint(
    data: &Problem,
    initial: &[Option<usize>],
    q: &[Vec<f64>],
    steps: usize,
) -> Result<Value> {
    let policy = data.policy(q)?;
    let gamma = data.spec.gamma;
    let mut leaf = vec![0.; data.input_width()];
    let mut ties = 0;
    let mut regret = 0.;
    let n = data.live.len() as f64;
    let uniform = policy
        .iter()
        .map(|a| if a.is_some() { 1. / n } else { 0. })
        .collect::<Vec<_>>();
    for (&s, row) in data.live.iter().zip(q) {
        let best = row
            .iter()
            .copied()
            .reduce(f64::max)
            .ok_or("empty live row")?;
        *leaf.get_mut(s).ok_or("missing leaf")? = best;
        ties += usize::from(row.iter().filter(|&&v| v == best).count() > 1);
        let a = policy
            .get(s)
            .copied()
            .flatten()
            .ok_or("missing recommendation")?;
        regret += data.optimal.get(s).ok_or("missing optimal value")?
            - data.model.action_value(s, a, gamma, &data.optimal)?;
    }
    let (model, minimum) = observed(data, steps)?;
    let exact = model.value_iteration(1., 1e-10, 10_000)?;
    if exact.residual > 1e-10 {
        return Err("empirical value iteration did not converge".into());
    }
    let mean = data
        .model
        .compare_policies_from(&uniform, initial, &policy, gamma, 256)?;
    let reset = data.model.compare_policies(initial, &policy, gamma, 256)?;
    Ok(json!({
        "steps":steps, "quality":data.score(q)?, "policy":policy,
        "ties":ties, "mean_action_regret":regret / n, "min_visits":minimum,
        "mean_effect":effects(mean)?, "start_effect":effects(reset)?,
        "observed_step":data.score(&backup(data, &model, 1., &leaf)?)?,
        "true_step":data.score(&backup(data, &data.model, gamma, &leaf)?)?,
        "observed_optimal":data.score(&backup(data, &model, 1., &exact.values)?)?,
    }))
}

fn trajectory(data: &Problem, model_seed: u64, arm: Arm) -> Result<Value> {
    let (mut learner, batches) = match Student::with_seed(data, model_seed)?.prepared {
        Prepared::Burn { initial, batches } => (*initial, batches),
        #[cfg(all(feature = "mlp-plan", any(feature = "cpu-fast", feature = "cuda-fast")))]
        Prepared::Schedule(..) => return Err("study needs the ordinary learner".into()),
    };
    let observations = data.observations()?;
    let refs = observations.iter().collect::<Vec<_>>();
    let first = learner.policy(Rule::Argmax).values(&refs)?;
    let baseline = data.policy(&first)?;
    let mut checkpoints = Vec::new();
    let mut begin = 0;
    for end in CHECKPOINTS {
        learner.fit_prepared(batches.get(begin..end).ok_or("missing study batches")?)?;
        let q = learner.policy(Rule::Argmax).values(&refs)?;
        checkpoints.push(checkpoint(data, &baseline, &q, end)?);
        begin = end;
    }
    Ok(json!({
        "spec":data.spec, "model_seed":model_seed, "arm":arm,
        "initial":data.score(&first)?, "policy":baseline, "checkpoints":checkpoints
    }))
}

pub(crate) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let seed = args.next().ok_or("expected replay seed")?.parse()?;
    let model_seed = args.next().ok_or("expected initial model seed")?.parse()?;
    if args.next().is_some() {
        return Err("expected --study DATA_SEED MODEL_SEED".into());
    }
    for task in [Task::Lake, Task::Inventory, Task::Cliff] {
        for arm in [
            Arm::Double,
            Arm::Dqn,
            Arm::Returns,
            Arm::Sync,
            Arm::Repeat,
            Arm::Resample,
        ] {
            emit(&trajectory(&replay(task, seed, arm)?, model_seed, arm)?)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_actions_hold_the_first_prefix_and_only_resample_transitions() -> Result<()> {
        for task in [Task::Lake, Task::Inventory, Task::Cliff] {
            let original = Problem::new(Spec {
                task,
                steps: FIRST,
                ..Spec::default()
            })?;
            let repeated = replay(task, original.spec.seed, Arm::Repeat)?;
            let fresh = replay(task, original.spec.seed, Arm::Resample)?;
            assert!(fresh.samples.starts_with(&original.samples));
            for ((row, draw), old) in repeated
                .samples
                .iter()
                .zip(&fresh.samples)
                .zip(original.samples.iter().cycle())
            {
                assert_eq!(row, old);
                assert_eq!(
                    (row.state, row.action, row.target),
                    (draw.state, draw.action, draw.target)
                );
            }
            assert_eq!(
                repeated.samples == fresh.samples,
                matches!(task, Task::Cliff)
            );
        }
        Ok(())
    }

    #[test]
    fn empirical_cliff_backup_charges_the_recorded_discount_once() -> Result<()> {
        let data = replay(Task::Cliff, 41, Arm::Double)?;
        assert!(observed(&data, 1).is_err());
        let (model, minimum) = observed(&data, FIRST)?;
        assert_eq!(minimum, 4);
        let leaf: Vec<_> = (0..data.input_width()).map(|s| s as f64).collect();
        assert_eq!(
            backup(&data, &model, 1., &leaf)?,
            backup(&data, &data.model, f64::from(data.spec.gamma as f32), &leaf)?
        );
        Ok(())
    }

    #[test]
    fn study_rejects_incomplete_or_extra_arguments() {
        for input in ["", "41", "41 41 41"] {
            assert!(run(input.split_whitespace().map(str::to_owned)).is_err());
        }
    }
}
