use super::*;
use crate::rl::{BatchInput, BatchPolicy, Decision, Env, EnvExt, Runner};
use crate::rng::Rng;
use crate::utility::GeneralSum;
use std::convert::Infallible;

type Obs = Discrete<usize, usize>;

fn limit(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn plans(gamma: f64, n: usize) -> Options<Sequences> {
    let mut seq = Sequences::default();
    seq.insert(2, [0, 1]).unwrap();
    seq.insert(3, [1, 2, 1]).unwrap();
    seq.insert(4, [2, 3, 2]).unwrap();
    Options::new(seq, gamma, limit(n)).unwrap()
}

fn at(state: usize) -> Obs {
    Discrete::new(state, [0, 1])
}

fn step(s: &Obs, a: &usize) -> Result<Step<Obs>, Infallible> {
    Ok(Step {
        observation: at(s.state + 1),
        reward: (s.state + *a + 1) as f64,
        discount: if s.state.is_multiple_of(2) { 0.5 } else { 0.75 },
        end: End::Continuing,
    })
}

#[test]
fn duration_uses_actual_prefix_and_exactly_one_external_gamma() {
    for gamma in [0., 0.125, 0.5, 1.] {
        for n in 1..=9 {
            for boundary in [End::Continuing, End::Truncated, End::Terminated] {
                let mut options = plans(gamma, n);
                let mut raw = Vec::new();
                let outcome = options
                    .run(Input::new(at(0), 4, 123), |s, a| {
                        let mut row = step(s, a)?;
                        if s.state == 4 {
                            row.end = boundary;
                        }
                        raw.push((*a, row.clone()));
                        Ok::<_, Infallible>(row)
                    })
                    .unwrap();
                let count = n.min(if boundary.done() { 5 } else { 8 });
                let expected = [0, 1, 1, 0, 1, 1, 0, 1].into_iter().take(count);
                assert!(expected.eq(raw.iter().map(|(a, _)| *a)));
                assert_eq!(outcome.info.duration.get(), count);
                assert_eq!(
                    outcome.info.reward_sum,
                    raw.iter().map(|(_, s)| s.reward).sum::<f64>()
                );
                assert_eq!(outcome.next.observation.state, count);
                assert_eq!(
                    outcome.next.end,
                    if boundary.done() && n >= 5 {
                        boundary
                    } else {
                        End::Continuing
                    }
                );
                let leaf = 7.;
                let reference = raw
                    .iter()
                    .rev()
                    .fold(leaf, |v, (_, row)| row.backup(gamma).apply(v));
                assert_eq!(outcome.next.backup(gamma).apply(leaf), reference);
                let reason = if outcome.next.end.done() {
                    Stop::Boundary
                } else if count == n {
                    Stop::Limit
                } else {
                    Stop::Finished
                };
                assert_eq!(outcome.info.stop, reason);
            }
        }
    }
}

#[test]
fn fixed_plans_reject_aliasing_cycles_and_empty_choices() {
    let mut seq = Sequences::default();
    assert_eq!(seq.insert(5, []), Err(Invalid::Empty));
    assert_eq!(seq.insert(5, [5]), Err(Invalid::Collision));
    seq.insert(5, [0, 1]).unwrap();
    assert_eq!(seq.insert(1, [0]), Err(Invalid::Collision));
    assert_eq!(seq.insert(5, [0]), Err(Invalid::Collision));
    let mut options = Options::new(seq, 0.9, limit(3)).unwrap();
    assert_eq!(
        options.menu(Discrete::new((), [0, 5])),
        Err(Invalid::Collision)
    );
    assert_eq!(options.menu(Discrete::new((), [1])).unwrap().actions, [1]);
    let result = options
        .run(Input::new(at(0), 5, 0), |_, _| {
            Ok::<_, ()>(Step::new(Discrete::new(1, [0]), 0.))
        })
        .unwrap();
    assert_eq!(result.info.duration.get(), 1);
    assert_eq!(result.info.stop, Stop::Finished);
    let mut compressed = Sequences::default();
    compressed.insert(1, [0]).unwrap();
    for id in 2..=usize::BITS {
        compressed.insert(id, [id - 1, id - 1]).unwrap();
    }
    assert_eq!(
        compressed.insert(usize::BITS + 1, [usize::BITS, usize::BITS]),
        Err(Invalid::Length)
    );
}

#[test]
fn primitive_and_options_share_the_menu_and_batch_compacts_both_stages() {
    let mut options = plans(0.5, 16);
    let menu = options.menu(at(2)).unwrap();
    assert_eq!(menu.actions, [0, 1, 2, 3, 4]);
    let inputs: Vec<_> = menu
        .actions
        .iter()
        .map(|&a| Input::new(at(a), a, 7))
        .collect();
    let mut reference = options.clone();
    let expected = inputs
        .iter()
        .cloned()
        .map(|input| reference.run(input, step).unwrap())
        .collect::<Vec<_>>();
    let mut order = Vec::new();
    let actual = options
        .run_batch(inputs, |requests, out| {
            order.push(requests.iter().map(|q| q.lane).collect::<Vec<_>>());
            for q in requests {
                out.push(step(q.observation, q.action)?);
            }
            Ok::<_, Infallible>(())
        })
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(
        order,
        [
            vec![0, 1, 2, 3, 4],
            vec![2, 3, 4],
            vec![3, 4],
            vec![3, 4],
            vec![4],
            vec![4],
            vec![4],
            vec![4]
        ]
    );
    assert_eq!(
        options.work(),
        Work {
            decisions: 5,
            environment_steps: 16,
            controller_queries: 17,
            controller_batches: 9,
            dynamics_batches: 8
        }
    );
}

#[derive(Clone, Default)]
struct Actor(Vec<Vec<usize>>);

impl BatchPolicy<Obs> for Actor {
    type Action = usize;
    type Info = ();
    type Error = Infallible;
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Obs>],
    ) -> Result<Vec<Decision<usize>>, Self::Error> {
        self.0.push(
            inputs
                .iter()
                .map(|input| input.observation().state)
                .collect(),
        );
        Ok(inputs
            .iter_mut()
            .map(|input| Decision::new((input.parts().1.next_u64() & 1) as usize))
            .collect())
    }
}

#[test]
fn a_policy_option_uses_fresh_reproducible_seeds_and_never_infers_finished_lanes() {
    let actor = PolicyOption {
        id: 2,
        policy: Actor::default(),
        initiate: |s: &Obs| s.state < 4,
        terminate: |c: &Call<'_, usize>| c.observation.state >= 4,
    };
    let identity = Projected::new(actor.clone(), Obs::clone, |_, a| a);
    let mut projected = Options::new(identity, 0.75, limit(8)).unwrap();
    let mut options = Options::new(actor, 0.75, limit(8)).unwrap();
    assert_eq!(options.menu(at(4)).unwrap().actions, [0, 1]);
    assert_eq!(
        options.run(Input::new(at(4), 2, 0), step),
        Err(Error::Unavailable { lane: 0 })
    );
    let inputs = [2, 3, 1].map(|s| Input::new(at(s), 2, 31 + s as u64));
    let mut scalar = options.clone();
    let expected = inputs.clone().map(|q| scalar.run(q, step).unwrap());
    let dynamics = |requests: &[Request<'_, usize>], out: &mut Vec<Step<Obs>>| {
        for q in requests {
            out.push(step(q.observation, q.action)?);
        }
        Ok::<_, Infallible>(())
    };
    let same = projected.run_batch(inputs.clone(), dynamics).unwrap();
    let actual = options.run_batch(inputs, dynamics).unwrap();
    assert_eq!(actual, expected);
    assert_eq!(same, actual);
    assert_eq!(projected.work(), options.work());
    assert_eq!(
        projected.controller.controller.policy.0,
        options.controller.policy.0
    );
    assert_eq!(
        options.controller.policy.0,
        [vec![2, 3, 1], vec![3, 2], vec![3]]
    );
}

struct Script(fn(&Call<'_, usize>) -> Option<Command<usize>>);
impl Controller<usize> for Script {
    type Error = Infallible;
    fn offer(&self, _: &Obs, out: &mut Vec<usize>) {
        out.push(2)
    }
    fn commands(
        &mut self,
        calls: &[Call<'_, usize>],
        out: &mut Vec<Command<usize>>,
    ) -> Result<(), Self::Error> {
        out.extend(calls.iter().filter_map(self.0));
        Ok(())
    }
}

#[test]
fn interrupt_is_a_decision_boundary_with_bootstrap_and_no_fictitious_step() {
    let controller = Script(|c| {
        Some(if c.elapsed == 2 {
            Command::Interrupt
        } else {
            Command::Act(1)
        })
    });
    let mut options = Options::new(controller, 0.5, limit(8)).unwrap();
    let result = options.run(Input::new(at(0), 2, 1), step).unwrap();
    assert_eq!(result.info.stop, Stop::Interrupted);
    assert_eq!(result.next.end, End::Continuing);
    assert_eq!(result.next.observation, at(2));
    assert_eq!(
        result.next.backup(0.5).apply(8.),
        2. + 0.25 * (3. + 0.375 * 8.)
    );
    assert_eq!(options.work().environment_steps, 2);
}

#[test]
fn malformed_actions_or_batches_cannot_move_another_lane() {
    for (script, error) in [
        (Script(|_| Some(Command::Finish)), Error::Empty { lane: 1 }),
        (Script(|_| None), Error::Count),
        (
            Script(|_| Some(Command::Act(5))),
            Error::Unavailable { lane: 1 },
        ),
    ] {
        let mut options = Options::new(script, 0.9, limit(5)).unwrap();
        let inputs = [0, 2].map(|a| Input::new(at(1), a, 0));
        let result = options.run_batch(inputs, |_, _: &mut Vec<Step<Obs>>| Err("unexpected call"));
        assert_eq!(result, Err(error));
        assert_eq!(options.work().environment_steps, 0);
    }
    let result = plans(0.9, 4).run_batch([Input::new(at(0), 0, 0)], |_, _: &mut Vec<Step<Obs>>| {
        Ok::<_, ()>(())
    });
    assert_eq!(result, Err(Error::Count));
}

#[test]
fn raw_numbers_are_checked_even_behind_a_zero_discount_or_terminal() {
    let mut plans = plans(0., 8);
    let bad = plans.run(Input::new(at(0), 2, 0), |_, _| {
        Ok::<_, ()>(Step {
            discount: f64::NAN,
            ..Step::terminal(at(1), 1.)
        })
    });
    assert_eq!(bad, Err(Error::Return(returns::Error::InvalidDiscount)));
    let bad = plans.run(Input::new(at(0), 2, 0), |s, _| {
        Ok::<_, ()>(Step::new(
            at(1),
            if s.state == 0 { 0. } else { f64::INFINITY },
        ))
    });
    assert_eq!(bad, Err(Error::Return(returns::Error::NonFinite)));
    let result = plans
        .run(Input::new(at(0), 2, 0), |s, _| {
            Ok::<_, ()>(Step::new(at(s.state + 1), GeneralSum([1., s.state as f64])))
        })
        .unwrap();
    assert_eq!(result.info.reward_sum, GeneralSum([2., 1.]));
    assert_eq!(result.next.reward, GeneralSum([1., 0.]));
}

#[derive(Default, Clone)]
struct Counter(usize);
impl Env for Counter {
    type Observation = Obs;
    type Action = usize;
    type Reward = f64;
    type Error = Infallible;
    fn reset(&mut self, _: &mut Rng) -> Result<Obs, Infallible> {
        self.0 = 0;
        Ok(at(self.0))
    }
    fn step(&mut self, a: &usize, _: &mut Rng) -> Result<Step<Obs>, Infallible> {
        let mut row = step(&at(self.0), a)?;
        self.0 += 1;
        if self.0 == 3 {
            row.end = End::Truncated;
        }
        Ok(row)
    }
}

#[test]
fn runner_and_repeat_share_discount_semantics_and_truncation_preserves_the_menu() {
    let gamma = 0.75;
    let mut repeated = Counter::default().repeat(limit(2), gamma).unwrap();
    let mut programs = Sequences::default();
    programs.insert(2, [1, 1]).unwrap();
    let mut env = Options::new(programs, gamma, limit(3))
        .unwrap()
        .environment(Counter::default(), 42);
    let mut rng = Rng::new(7);
    assert_eq!(env.step(&2, &mut rng), Err(Error::NeedsReset));
    repeated.reset(&mut rng).unwrap();
    env.reset(&mut rng).unwrap();
    for duration in [2, 1] {
        let a = env.step(&2, &mut rng).unwrap();
        let b = repeated.step(&1, &mut rng).unwrap();
        assert_eq!(a.observation.actions, [0, 1, 2]);
        assert_eq!(
            a.map_observation(|o| o.state),
            b.map_observation(|o| o.state)
        );
        assert_eq!(env.last().unwrap().duration.get(), duration);
    }
    assert_eq!(env.step(&2, &mut rng), Err(Error::NeedsReset));
    assert!(env.last().is_none());
    let mut runner = Runner::new(env, 4);
    let mut policy = |_: &Obs, _: &mut Rng| Ok::<_, Infallible>(Decision::new(2));
    assert_eq!(runner.step(&mut policy).unwrap().next.observation.state, 2);
    assert_eq!(runner.step(&mut policy).unwrap().next.end, End::Truncated);
    assert_eq!(runner.step(&mut policy).unwrap().observation.state, 0);
}

mod _accounting;
mod _batch;
mod _combined;
mod _evaluation;
mod _interrupt;
mod _nested;
mod _projected;

#[test]
fn empirical_model_learns_the_joint_continuation_of_unequal_durations() {
    use crate::rl::{Transition, mdp::Empirical};
    let mut world = Empirical::new(3, 3).unwrap();
    let mut timed = Empirical::new(4, 3).unwrap();
    let controller = Script(|c| {
        Some(if c.observation.state == 1 {
            Command::Finish
        } else {
            Command::Act(0)
        })
    });
    let mut options = Options::new(controller, 0.5, limit(8)).unwrap();
    for n in [1, 3] {
        let mut age = 0;
        let row = options
            .run(Input::new(at(0), 2, 3), |_, _| {
                age += 1;
                Ok::<_, Infallible>(Step {
                    discount: 0.5,
                    ..Step::new(at(usize::from(age == n)), 2.)
                })
            })
            .unwrap();
        assert_eq!(row.info.duration.get(), n);
        // In the second task the same physical endpoint has different values at different arrival times. Use distinct keys for (endpoint, one step) and (endpoint, three steps).
        let clock_key = if row.info.duration.get() == 1 { 1 } else { 2 };
        timed
            .observe(&Transition {
                observation: Discrete::new(0, [2]),
                action: 2,
                next: row
                    .next
                    .clone()
                    .map_observation(|_| Discrete::new(clock_key, [0])),
                info: row.info,
            })
            .unwrap();
        world
            .observe(&Transition {
                observation: Discrete::new(0, [2]),
                action: 2,
                next: row.next.map_observation(|s| Discrete::new(s.state, [0])),
                info: row.info,
            })
            .unwrap();
    }
    world
        .observe(&Transition {
            observation: Discrete::new(1, [0]),
            action: 0,
            next: Step::terminal(Discrete::new(2, []), 8.),
            info: (),
        })
        .unwrap();
    let snapshot = world.snapshot(0).unwrap();
    let got = snapshot.action_value(0, 2, 0.5, &[0., 8., 0.]).unwrap();
    let short = 2. + 0.25 * 8.;
    let long = 2. + 0.25 * (2. + 0.25 * (2. + 0.25 * 8.));
    assert_eq!(got, (short + long) / 2.);
    for (key, reward) in [(1, 8.), (2, 0.)] {
        timed
            .observe(&Transition {
                observation: Discrete::new(key, [0]),
                action: 0,
                next: Step::terminal(Discrete::new(3, []), reward),
                info: (),
            })
            .unwrap();
    }
    let timed = timed.snapshot(0).unwrap();
    assert_eq!(timed.outcomes(0, 2).unwrap().len(), 2);
    let estimate = timed
        .evaluate_policy(&[Some(2), Some(0), Some(0), None], 0.5, 2)
        .unwrap();
    let delayed = 2. + 0.25 * (2. + 0.25 * 2.);
    assert_eq!(estimate[0], (short + delayed) / 2.);
    assert!(estimate[0] < got);
}
