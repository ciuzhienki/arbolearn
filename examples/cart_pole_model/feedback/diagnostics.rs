//! Inspect the retained allocations and exact simulator state only after all crossed interventions finish.

use super::*;

type Diagnosis = ([f64; 4], String, [Option<u32>; 2], [Option<u32>; 2]);

impl Comparison<'_> {
    pub(super) fn inspect(
        &self,
        train: u64,
        trial: usize,
        prefix: usize,
        (obs, exact, info): (View, [f64; 4], Fork),
    ) -> Result<Diagnosis> {
        let Self {
            law, cubic, study, ..
        } = *self;
        let actual = |s, a| -> Result<_> {
            let next = CartPole::simulate(s, a)?;
            Ok((next.observation, next.end.done()))
        };
        let fitted = |s, a| -> Result<_> {
            let next = cubic.motion.step(&s, a)?;
            Ok((next.observation.state, next.end.done()))
        };
        let real = latest_pushes(exact, &actual)?;
        let forecast = latest_pushes(obs.state, &fitted)?;
        let detail = match &info {
            Fork::Reviewed([a, b], _) => format!("{} vs {}", a.summary(), b.summary()),
            Fork::Visits(scores) => format!("{scores:?}"),
            Fork::Guard(pick, checked, path) => {
                let mut real_state = exact;
                let mut predicted = obs.state;
                let mut failure = None;
                for (index, &a) in path.iter().enumerate() {
                    let (next, done) = fitted(predicted, a)?;
                    if done {
                        return Err("the model rejected its own witness".into());
                    }
                    predicted = next;
                    if failure.is_none() {
                        let (next, done) = actual(real_state, a)?;
                        real_state = next;
                        if done {
                            failure = Some(index + 1);
                        }
                    }
                }
                format!("proposed={pick} {checked:?} witness={path:?} actual_failure={failure:?}")
            }
        };

        if let Fork::Reviewed(_, Some(trees)) = info {
            let center = stabilization::Consensus::CENTER;
            for ((estimate, n, tree), (other, _, _)) in trees.iter().zip(trees.iter().rev()) {
                let evidence = tree.outcome().tree_evidence(center.rules())?;
                println!(
                    "reads train {train} trial {trial} visits {n} estimate {estimate:?} {evidence:?}"
                );
                if let Trace::Consensus {
                    taper: Some(_),
                    budgets: false,
                } = study
                {
                    // Cross the two evaluators with both allocations. Only the stored handles enter this diagnostic.
                    let mut changed = 0;
                    let original = tree.outcome();
                    let fixed =
                        original.revalue_with_predictions(center.rules(), |node, value| {
                            let state = tree
                                .node_handle(node)
                                .ok_or(arbolearn::root::Error::NoDecision)?;
                            let cost = law.value().cost(state.map(f64::from));
                            let new = other.value(cost);
                            changed += usize::from(value != new);
                            Ok(new)
                        })?;
                    println!(
                        "frozen train {train} trial {trial} visits {n} allocation {estimate:?} estimate {other:?} changed {changed} {fixed:?}"
                    );
                }
            }
            let live = (CartPole::LIMIT - prefix).min(128);
            let baseline = |s: &[f64; 4]| push(law, s.map(|x| x as f32));
            let controller = |s: &State| push(law, *s);
            let actual_steps = feedback_tail(exact, live, baseline, &actual)?;
            let fitted_steps = feedback_tail(obs.state, live, controller, &fitted)?;
            println!(
                "tails train {train} trial {trial} horizon {live} actual {actual_steps:?} fitted {fitted_steps:?}"
            );
        }

        Ok((exact, detail, real, forecast))
    }
}

// Hold the controller fixed after the disputed first push. A simulated failure is evidence about this trajectory only. It is never a proof.
fn feedback_tail<S: Copy>(
    start: S,
    limit: usize,
    action: impl Fn(&S) -> usize,
    step: &impl Fn(S, usize) -> Result<(S, bool)>,
) -> Result<[Option<usize>; 2]> {
    let mut result = [None; 2];
    for (first, failed) in result.iter_mut().enumerate() {
        let mut s = start;
        for i in 0..limit {
            let a = if i == 0 { first } else { action(&s) };
            let (next, terminal) = step(s, a)?;
            if terminal {
                *failed = Some(i + 1);
                break;
            }
            s = next;
        }
    }
    Ok(result)
}

// Score an action by the longest survival among all continuations through the next 12 pushes. None means at least one path remains open. Termination on the last push is distinct from a surviving path.
fn latest_pushes<S: Copy>(
    state: S,
    step: &impl Fn(S, usize) -> Result<(S, bool)>,
) -> Result<[Option<u32>; 2]> {
    fn visit<S: Copy>(
        state: S,
        action: usize,
        left: u32,
        step: &impl Fn(S, usize) -> Result<(S, bool)>,
    ) -> Result<Option<u32>> {
        let (child, done) = step(state, action)?;
        if done {
            return Ok(Some(1));
        }
        if left <= 1 {
            return Ok(None);
        }
        let mut best = 0;
        for a in 0..2 {
            let Some(count) = visit(child, a, left - 1, step)? else {
                return Ok(None);
            };
            best = best.max(count);
        }
        Ok(Some(1 + best))
    }
    Ok([
        visit(state, 0, CHECK_DEPTH, step)?,
        visit(state, 1, CHECK_DEPTH, step)?,
    ])
}

#[test]
fn a_forced_termination_on_the_last_edge_still_counts() -> Result<()> {
    let boundary = |state, action| Ok((state + 1, state == 11 && action == 1));
    assert_eq!(latest_pushes(0, &boundary)?, [None, None]);
    assert_eq!(
        latest_pushes(0, &|s, _| Ok((s + 1, s == 11)))?,
        [Some(12); 2]
    );
    assert_eq!(
        latest_pushes(0, &|s, a| Ok((s + 1, a == 0)))?,
        [Some(1), None]
    );
    Ok(())
}
