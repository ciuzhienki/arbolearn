//! Compare replay interventions on two grid tasks and stochastic variants.
//! No learned state or final test outcomes pass between seeds or tasks.
mod common;
use arbolearn::{
    rl::{Replay, Transition, mdp::Mdp, training::Learner},
    rng::Rng,
    root::Rule,
};
use arbolearn_envs::{CliffWalking, FrozenLake};
use arbolearn_validation::{
    PairedGate,
    tuning::{Tuner, Updates},
};
use common::{GAMMA, Grid, Obs, Result, Row, Table, rollout, score, test};
use std::num::NonZeroUsize;

const ROUNDS: usize = 4;
const SCREENING: u32 = 64;

struct Data {
    dynamics: Option<Mdp>,
    views: Vec<Obs>,
    replay: Replay<Row>,
}

#[derive(Clone, Default)]
struct Checkpoint {
    online: Table,
    target: Table,
}

impl Data {
    // Equal coverage of each live (state, action), independently of how
    // often it occurs under the current policy. Only the reanalysis arm
    // sees the full distribution while training.
    fn collect(dynamics: Mdp, seed: u64) -> Result<Self> {
        let mut rng = Rng::new(seed);
        let views = (0..dynamics.states())
            .map(|s| Obs::new(s, dynamics.legal(s).unwrap_or_default()))
            .collect::<Vec<_>>();
        let count: usize = views.iter().map(|obs| obs.actions.len()).sum();
        let mut replay = Replay::new(NonZeroUsize::try_from(8 * count)?);
        for obs in &views {
            for &action in &obs.actions {
                for _ in 0..8 {
                    let next = dynamics.sample(obs.state, action, &mut rng)?;
                    replay.push(Transition {
                        observation: obs.clone(),
                        action,
                        info: (),
                        next,
                    });
                }
            }
        }
        Ok(Self {
            dynamics: Some(dynamics),
            views,
            replay,
        })
    }

    fn restrict(&mut self, source: Source) -> Result<()> {
        match source {
            Source::Exact => {}
            Source::Samples => self.dynamics = None,
            Source::Fitted => {
                let model = self.dynamics.take().ok_or("no model dimensions")?;
                let mut fit = arbolearn::rl::mdp::Empirical::new(model.states(), model.actions())?;
                for row in self.replay.iter() {
                    fit.observe(row)?;
                }
                self.dynamics = Some(fit.snapshot(model.start())?);
            }
        }
        Ok(())
    }

    fn train(&self, old: &Checkpoint, plan: Updates, seed: u64) -> Result<Checkpoint> {
        let mut rng = Rng::new(seed);
        let mut next = old.clone();
        for _ in 0..plan.steps.get() {
            let rows = self
                .replay
                .sample(&mut rng, plan.batch_size.get())
                .ok_or("empty replay")?;
            if plan.reanalyze {
                let dynamics = self.dynamics.as_ref().ok_or("missing reanalysis model")?;
                let leaf = self
                    .views
                    .iter()
                    .map(|obs| next.target.greedy_value(obs).unwrap_or_default())
                    .collect::<Vec<_>>();
                let labels = rows
                    .iter()
                    .map(|r| dynamics.action_value(r.observation.state, r.action, GAMMA, &leaf))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                next.online.update_returns(&rows, &labels, plan.rate)?;
            } else {
                next.online
                    .learner(plan.rate, GAMMA, Rule::Argmax)?
                    .with_critic(&next.target)
                    .update(&rows)?;
            }
            if plan.refresh {
                next.target.clone_from(&next.online);
            }
        }
        Ok(next)
    }
}

#[derive(Default)]
struct Cost {
    draws: usize,
    labels: usize,
    updates: usize,
    copies: usize,
}

impl Cost {
    fn add(&mut self, plan: Updates) {
        let count = plan.batch_size.get() * plan.steps.get();
        self.draws += count;
        self.updates += plan.steps.get();
        if plan.reanalyze {
            self.labels += count;
        }
        if plan.refresh {
            self.copies += plan.steps.get();
        }
    }
}

#[derive(Clone, Copy)]
enum Source {
    Exact,
    Fitted,
    Samples,
}

#[derive(Clone, Copy)]
enum Retry {
    Never,
    Always,
    Cold,
    Guarded,
}

struct Record {
    fixed: (f64, f64),
    tuned: (f64, f64),
    exact: (f64, f64),
    same_draws: (f64, f64),
    fixed_expected: f64,
    tuned_expected: f64,
    accepted: usize,
    attempts: Cost,
    kept: Cost,
    trials: usize,
    used: usize,
    center: Updates,
}

// Both deployments use the same state representation and action effects.
// These final trials are independent of the screening and confirmation budgets.
fn deployments(
    task: &impl Grid,
    fixed: &Table,
    tuned: &Table,
    seed: u64,
) -> Result<[(f64, f64); 2]> {
    common::holdout(task, seed, |start| {
        Ok(common::paired(task, fixed, tuned, start)?.episodes)
    })
}

fn compare(task: impl Grid, seed: u64, retry: Retry, source: Source) -> Result<Record> {
    let mut rng = Rng::new(seed);
    let mut data = Data::collect(task.dynamics()?, rng.next_u64())?;
    let mut study = Tuner::new(
        PairedGate::new(0.0..=1.0, 0.05)?,
        SCREENING,
        256.try_into()?,
        rng.next_u64(),
    );
    // Holdout scenarios are inaccessible to the search callbacks.
    let test_seed = rng.next_u64() | (3 << 62);
    let draws = 4096.try_into()?;
    let batch = 64.try_into()?;
    let fixed = Updates::start(0.5, draws, batch).ok_or("invalid rate")?;
    let mut center = fixed;
    let mut incumbent = Checkpoint::default();
    let mut attempts = Cost::default();
    let mut kept = Cost::default();
    let mut accepted = 0;
    let mut trials = 0;
    let mut horizon = 1;
    let mut used = 0;
    let guarded = matches!(retry, Retry::Guarded);
    let seeds = std::array::from_fn::<_, ROUNDS, _>(|_| rng.next_u64());
    let mut control = Checkpoint::default();
    let mut exact = Checkpoint::default();
    for seed in seeds {
        control = data.train(&control, fixed, seed)?;
        exact = data.train(
            &exact,
            Updates {
                reanalyze: true,
                ..fixed
            },
            seed,
        )?;
        if guarded {
            attempts.add(fixed);
        }
    }
    // The exact controller above is for final comparison only. Drop the
    // real model before any learner can use it in a limited-data run.
    data.restrict(source)?;
    if guarded {
        incumbent = control.clone();
        horizon = ROUNDS;
    }
    while used < ROUNDS {
        let mut options = center.candidates(draws, batch);
        options.retain(|a| {
            a.rate <= 1. && (!guarded || *a != fixed) && (data.dynamics.is_some() || !a.reanalyze)
        });
        let trial = study
            .run(
                &incumbent,
                &options,
                |old, &proposal, seed| {
                    // For a full retrain, compare fresh learners on the
                    // very same replay stream as the ordinary controller.
                    let mut fresh = Rng::new(seed);
                    let mut next = if guarded {
                        Checkpoint::default()
                    } else {
                        old.clone()
                    };
                    for (block, &common) in seeds.iter().take(horizon).enumerate() {
                        let draw = if guarded {
                            common
                        } else if block == 0 {
                            seed
                        } else {
                            fresh.next_u64()
                        };
                        attempts.add(proposal);
                        next = data.train(&next, proposal, draw)?;
                    }
                    Ok(next)
                },
                |model, start| {
                    let ep = rollout(&task, &model.online, start)?;
                    trials += 1;
                    Ok::<_, Box<dyn std::error::Error>>(score(&task, &ep))
                },
            )
            .map_err(|e| e.to_string())?;
        let Some(promoted) = trial.promoted else {
            if guarded {
                for _ in 0..ROUNDS {
                    kept.add(fixed);
                }
                used = ROUNDS;
                break;
            }
            // The current test may be inconclusive before any candidate
            // reaches the goal. Revisit the frozen checkpoint with more
            // learning time. Never train on a rejected model.
            if matches!(retry, Retry::Never)
                || matches!(retry, Retry::Cold) && accepted > 0
                || horizon == ROUNDS - used
                || trial.confirmation.stop == arbolearn_validation::Stop::Decline
            {
                break;
            }
            horizon = (2 * horizon).min(ROUNDS - used);
            continue;
        };
        accepted += 1;
        center = *options.get(trial.winner).ok_or("unknown intervention")?;
        for _ in 0..horizon {
            kept.add(center);
        }
        used += horizon;
        horizon = 1;
        incumbent = promoted;
    }
    // Price the proposal search against spending the same number of
    // draws on ordinary updates. The initial four blocks share seeds.
    let mut spent = 0;
    let mut matched = Checkpoint::default();
    while spent < attempts.draws {
        let count = (attempts.draws - spent).min(draws.get());
        if !count.is_multiple_of(fixed.batch_size.get()) {
            return Err("incomplete reference batch".into());
        }
        let index = spent / draws;
        let draw = seeds.get(index).copied().unwrap_or_else(|| rng.next_u64());
        let steps = (count / fixed.batch_size).try_into()?;
        matched = data.train(&matched, Updates { steps, ..fixed }, draw)?;
        spent += count;
    }
    // Oracle audit after every learned policy is frozen. A real start
    // measures achieved reward, this expectation removes transition noise.
    let oracle = task.dynamics()?;
    let expected = |table: &Table| -> Result<f64> {
        let actions = common::actions(&data.views, table)?;
        let values = oracle.evaluate_policy(&actions, 1., common::HORIZON)?;
        values
            .get(oracle.start())
            .copied()
            .ok_or_else(|| "bad start state".into())
    };
    let same_draws = test(&task, &matched.online, test_seed)?;
    let fixed_expected = expected(&control.online)?;
    // The guarded fallback is a clone of the control and never learns
    // from rejected proposals. It needs only one policy evaluation.
    let unchanged = guarded && accepted == 0;
    let tuned_expected = if unchanged {
        fixed_expected
    } else {
        expected(&incumbent.online)?
    };
    let exact = test(&task, &exact.online, test_seed)?;
    let [fixed, tuned] = if unchanged {
        [test(&task, &control.online, test_seed)?; 2]
    } else {
        deployments(&task, &control.online, &incumbent.online, test_seed)?
    };
    Ok(Record {
        same_draws,
        fixed_expected,
        tuned_expected,
        exact,
        fixed,
        tuned,
        accepted,
        attempts,
        kept,
        trials,
        used,
        center,
    })
}

fn evaluate(name: &str, task: impl Grid, seed: u64, retry: Retry, source: Source) -> Result<()> {
    let Record {
        fixed: (a, b),
        tuned: (c, d),
        exact: (e, f),
        same_draws: (g, h),
        fixed_expected,
        tuned_expected,
        accepted,
        attempts,
        kept,
        trials,
        used,
        center,
    } = compare(task, seed, retry, source)?;
    println!(
        "{name},{seed},{a},{b},{c},{d},{accepted},{},{},{},{},{},{},{},{},{},{},{},{},{},{e},{f},{used},{g},{h},{fixed_expected},{tuned_expected}",
        attempts.draws,
        attempts.labels,
        attempts.updates,
        attempts.copies,
        trials,
        kept.draws,
        kept.labels,
        kept.updates,
        kept.copies,
        center.rate,
        center.batch_size,
        center.steps,
        usize::from(center.reanalyze)
    );
    Ok(())
}

fn main() -> Result<()> {
    println!(
        "task,seed,fixed_success,fixed_return,tuned_success,tuned_return,promotions,draws,model_labels,updates,target_copies,validation_episodes,kept_draws,kept_labels,kept_updates,kept_copies,last_rate,last_batch,last_steps,last_model,exact_success,exact_return,accepted_blocks,same_draws_success,same_draws_return,fixed_expected,tuned_expected"
    );
    let mut retry = Retry::Guarded;
    let mut source = Source::Samples;
    let mut seeds = 0..16;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--single-window" => retry = Retry::Never,
            "--retry" => retry = Retry::Always,
            "--cold" => retry = Retry::Cold,
            "--exact" => source = Source::Exact,
            "--fitted" => source = Source::Fitted,
            "--held-out" => seeds = 10_000..10_064,
            _ => return Err(format!("unknown option {arg}").into()),
        }
    }
    for seed in seeds {
        evaluate("ice", FrozenLake::default(), seed, retry, source)?;
        evaluate("dry", FrozenLake::dry(), seed, retry, source)?;
        evaluate("cliff", CliffWalking::default(), seed, retry, source)?;
        evaluate("slippery", CliffWalking::slippery(), seed, retry, source)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_holdouts_reproduce_both_score_columns_after_a_late_split() -> Result<()> {
        // Both go up and then right eleven times. Only the second
        // controller descends to the goal from state 35.
        let mut fixed = Table::default();
        for state in 24..35 {
            fixed.set(state, 1, 1.)?;
        }
        let mut tuned = fixed.clone();
        tuned.set(35, 2, 1.)?;
        let seed = 3 << 62;
        for task in [CliffWalking::default(), CliffWalking::slippery()] {
            let separate = [test(&task, &fixed, seed)?, test(&task, &tuned, seed)?];
            assert_eq!(deployments(&task, &fixed, &tuned, seed)?, separate);
            assert_eq!(deployments(&task, &tuned, &tuned, seed)?, [separate[1]; 2]);
        }
        assert_eq!(
            deployments(&CliffWalking::default(), &fixed, &tuned, seed)?,
            [(0., -100.), (1., -13.)]
        );
        Ok(())
    }

    #[test]
    fn no_reanalysis_without_a_model() {
        let run = compare(FrozenLake::default(), 1, Retry::Guarded, Source::Samples).unwrap();
        assert_eq!(run.attempts.labels, 0);
        assert_eq!(run.kept.labels, 0);
        let fit = compare(FrozenLake::default(), 1, Retry::Guarded, Source::Fitted).unwrap();
        assert_eq!((run.fixed, run.exact), (fit.fixed, fit.exact));
        assert_eq!(fit.attempts.labels, ROUNDS * 4096);
    }

    #[test]
    fn promoting_on_fast_success_can_reduce_expected_reward() {
        // The gate observes goal attainment and elapsed time, not fall costs.
        // An independent finite-horizon evaluation rules out sampling noise.
        for seed in [10_004, 10_007, 10_031] {
            let trial = compare(
                CliffWalking::slippery(),
                seed,
                Retry::Guarded,
                Source::Exact,
            )
            .unwrap();
            assert!(trial.accepted > 0, "{seed}");
            assert!(trial.tuned.0 > trial.fixed.0, "{seed}");
            assert!(trial.tuned.1 < trial.fixed.1, "{seed}");
            assert!(trial.tuned_expected < trial.fixed_expected, "{seed}");
        }
    }

    #[test]
    fn an_untrained_incumbent_is_a_bad_fallback_on_a_long_chain() {
        let task = CliffWalking::default();
        let short = compare(task.clone(), 0, Retry::Never, Source::Exact).unwrap();
        assert_eq!(short.accepted, 0);
        assert_eq!(short.tuned.0, 0.);
        assert_eq!(short.fixed.0, 1.);
        let safe = compare(task, 0, Retry::Guarded, Source::Exact).unwrap();
        assert_eq!(safe.accepted, 0);
        assert_eq!(safe.fixed, short.fixed);
        assert_eq!(safe.tuned, safe.fixed);
        assert_eq!(safe.kept.draws, ROUNDS * 4096);
        assert!(safe.attempts.draws > safe.kept.draws);
    }
}
