//! Complete tree variations with the same local feedback. A predicted
//! trajectory can be invalidated by the next real observation.
use super::*;
use arbolearn::rl::planning::{Play, RolloutPlan};
use std::cell::Cell;

const HORIZON: usize = 48;
const CAP: u32 = 256;

#[derive(Default)]
struct Work {
    decisions: u64,
    changed: u64,
    calls: u64,
    reused: u64,
    kept: u64,
    invalidated: u64,
    checks: u64,
}

// The cached state is valid only along the current replay. On rebase
// carry just the action, then look it up in the new tree.
struct Push {
    index: usize,
    successor: Option<State>,
}

fn trace(
    tree: &arbolearn::model::ModelSearch<State, usize, f64>,
) -> impl FnMut(usize) -> std::result::Result<Push, PlanError> + '_ {
    let mut known = follow::cursor(tree);
    move |action| {
        Ok(Push {
            index: action,
            successor: known(action)?,
        })
    }
}

// Count only steps that leave the model alive. This distinguishes a
// genuine witness from termination on the very last simulated step.
fn transition(
    motion: Motion<'_>,
    state: &State,
    action: usize,
) -> std::result::Result<Step<State>, PlanError> {
    let edge = motion.step(state, action).map_err(|_| PlanError::Model)?;
    let next = edge.observation.state;
    match edge.end {
        End::Terminated => Ok(Step::terminal(next, 0.)),
        End::Continuing => Ok(Step::new(next, 1.)),
        End::Truncated => Err(PlanError::Model),
    }
}

pub(super) fn study(
    law: &Law,
    cubic: Controller<'_>,
    budget: u32,
    start: u64,
    trials: usize,
    report: impl Fn(&str, Metrics),
) -> Result<()> {
    let guard = SurvivalGuard {
        horizon: NonZeroU32::new(12).ok_or("empty guard horizon")?,
        budget: CAP,
    };
    let extra = ordered(law, cubic.motion);
    for (label, lambda) in [("SevenEighths", 0.875), ("Full", 1.)] {
        for (prefix, carry) in [
            (1, false),
            (1, true),
            (4, false),
            (4, true),
            (12, false),
            (12, true),
        ] {
            let calls = Cell::new(0_u32);
            let reused = Cell::new(0_u64);
            let mut plan = RolloutPlan::new(
                [0.; 4],
                |state, push: &Push| {
                    if let Some(next) = push.successor {
                        reused.set(reused.get() + 1);
                        Ok(Step::new(next, 1.))
                    } else {
                        calls.set(calls.get() + 1);
                        transition(cubic.motion, state, push.index)
                    }
                },
                HORIZON,
                1.,
            )?;
            let mut work = Work::default();
            let mut planner = Planner::new(Use::Both.guide(law, cubic)?, budget);
            planner.spec.noise = Noise::Zero;
            planner.play = Play::Mode;
            let clock = follow::Deadline::new();
            let mut active = false;
            let mut policy = planner
                .recurrent()
                .with_tree_policy(stabilization::covered(lambda))
                .with_review(|obs: &View, tree, decision| {
                    if clock.first() {
                        active = false;
                    }
                    let pick = decision.action;
                    work.decisions += 1;
                    let steps = clock.take(HORIZON as u32)?;
                    let depth = steps.get() as usize;
                    if law.value().cost(obs.state.map(f64::from)) < 16. {
                        active = false;
                        return Ok(pick);
                    }
                    calls.set(0);
                    let live = |v: f64| v == depth as f64;
                    let actor = |state: &State| push(law, *state);
                    let mut open = false;
                    if active {
                        let mut cached = trace(tree);
                        let checked = plan
                            .try_rebase(obs.state, depth, |_, state, previous| {
                                cached(previous.map_or_else(|| actor(state), |p| p.index))
                            })
                            .map_err(|_| PlanError::Model)?;
                        open = live(checked.value);
                        work.kept += u64::from(open);
                        work.invalidated += u64::from(!open);
                    }
                    for action in [pick, 1 - pick] {
                        if open {
                            break;
                        }
                        let path = tree
                            .outcome()
                            .variation(action, prefix)
                            .ok_or(PlanError::Model)?;
                        let mut line = path.into_iter();
                        let mut cached = trace(tree);
                        let mut step =
                            |state: &State| cached(line.next().unwrap_or_else(|| actor(state)));
                        let trial = if action == pick && !active {
                            plan.try_rebase(obs.state, depth, |_, state, _| step(state))
                        } else {
                            plan.try_rollout(|_, state| step(state))
                        }
                        .map_err(|_| PlanError::Model)?;
                        open = live(trial.value);
                    }
                    let spent = calls.get();
                    work.calls += u64::from(spent);
                    let left = guard.budget.checked_sub(spent).ok_or(PlanError::Model)?;
                    active = open && carry;
                    let action = if open {
                        plan.advance().ok_or(PlanError::Model)?.action.index
                    } else {
                        // A lost sample is inconclusive. Test for a forced
                        // loss with the same global allowance of 256 calls.
                        work.checks += 1;
                        let (proof, _) = SurvivalGuard {
                            budget: left,
                            horizon: guard.horizon.min(steps),
                        }
                        .compare_all(tree, pick, extra)
                        .map_err(|_| PlanError::Model)?;
                        work.calls += u64::from(proof.calls);
                        work.reused += proof.reused;
                        proof.action
                    };
                    work.changed += u64::from(pick != action);
                    Ok(action)
                });
            let measured = cubic
                .start
                .score_with_reset(&mut policy, start, trials, || clock.reset())?;
            work.reused += reused.get();
            let mode = if carry { "Keep" } else { "New" };
            let name = format!("{label}{mode}{prefix}");
            report(&name, measured);
            let Work {
                decisions,
                changed,
                calls,
                reused,
                kept,
                invalidated,
                checks,
            } = work;
            println!(
                "follow {name} start {start} budget {budget} decisions {decisions} changed {changed} calls {calls} reused {reused} kept {kept} invalidated {invalidated} checks {checks}"
            );
        }
    }
    Ok(())
}

#[test]
fn a_terminating_push_cannot_satisfy_the_horizon() -> Result<()> {
    let edge = transition(Motion::Exact, &[2.39, 2., 0., 0.], 1)?;
    assert_eq!(edge.end, End::Terminated);
    assert_eq!(edge.reward, 0.);
    let safe = transition(Motion::Exact, &[0.; 4], 0)?;
    assert_eq!(safe.end, End::Continuing);
    assert_eq!(safe.reward, 1.);
    const { assert!(HORIZON * 3 < CAP as usize) };
    Ok(())
}
