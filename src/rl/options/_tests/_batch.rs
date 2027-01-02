use super::*;
use std::cell::{Cell, RefCell};

#[derive(Default)]
struct Probe {
    growths: Cell<usize>,
    calls: Vec<Vec<(usize, usize, u64)>>,
    illegal_after: Option<usize>,
    duplicate: bool,
}

impl Controller<usize> for Probe {
    type Error = Infallible;

    fn offer(&self, _: &Obs, out: &mut Vec<usize>) {
        assert!(out.is_empty());
        if out.capacity() == 0 {
            self.growths.set(self.growths.get() + 1);
        }
        out.push(2);
        if self.duplicate {
            out.extend([3, 2]);
        }
    }

    fn commands(
        &mut self,
        calls: &[Call<'_, usize>],
        out: &mut Vec<Command<usize>>,
    ) -> Result<(), Self::Error> {
        assert!(out.is_empty());
        self.calls
            .push(calls.iter().map(|c| (c.lane, c.elapsed, c.seed)).collect());
        for call in calls {
            let action = if self.illegal_after == Some(call.elapsed) {
                9
            } else {
                (call.seed & 1) as usize
            };
            out.push(Command::Act(action));
        }
        Ok(())
    }
}

#[test]
fn simulation_rejects_ambiguous_options_before_moving_any_lane() {
    let controller = Probe {
        duplicate: true,
        ..Probe::default()
    };
    let mut options = Options::new(controller, 1., limit(1)).unwrap();
    let terminal = Discrete::new(0, []);
    assert_eq!(options.menu(terminal.clone()), Ok(terminal.clone()));
    assert_eq!(
        options.run(Input::new(terminal, 2, 0), step),
        Err(Error::Unavailable { lane: 0 })
    );
    assert_eq!(options.controller.growths.get(), 0);
    assert_eq!(options.menu(at(0)), Err(Invalid::Collision));
    let choice = Input::new(at(0), 2, 7);
    assert_eq!(
        options.run(choice.clone(), step),
        Err(Error::Menu(Invalid::Collision))
    );
    let primitive = Input::new(at(0), 0, 0);
    for inputs in [[primitive.clone(), choice.clone()], [choice, primitive]] {
        let result = options.run_batch(inputs, |_, _: &mut Vec<Step<Obs>>| Err("moved"));
        assert_eq!(result, Err(Error::Menu(Invalid::Collision)));
    }
    assert!(options.controller.calls.is_empty());
    assert_eq!(options.work(), Work::default());
}

#[test]
fn shrinking_to_one_lane_keeps_the_slot_sequence_seeds_and_work() {
    let mut batch = Options::new(Probe::default(), 0.5, limit(8)).unwrap();
    let inputs = [(0, 1), (2, 2), (2, 6), (2, 1), (2, 2), (1, 1)]
        .map(|(id, cap)| Input::new(at(0), id, 29).with_remaining(limit(cap)));
    let mut scalar = Options::new(Probe::default(), 0.5, limit(8)).unwrap();
    let expected = inputs.clone().map(|input| scalar.run(input, step).unwrap());
    let mut submitted = Vec::new();
    let got = batch
        .run_batch(inputs, |requests, out| {
            assert!(out.is_empty());
            submitted.push(requests.iter().map(|q| q.lane).collect::<Vec<_>>());
            for q in requests {
                out.push(step(q.observation, q.action)?);
            }
            Ok::<_, Infallible>(())
        })
        .unwrap();
    assert_eq!(got, expected);
    assert_eq!(scalar.controller.growths.get(), 4);
    assert_eq!(batch.controller.growths.get(), 1);
    assert_eq!(
        submitted,
        [
            vec![0, 1, 2, 3, 4, 5],
            vec![1, 2, 4],
            vec![2],
            vec![2],
            vec![2],
            vec![2]
        ]
    );
    let mut rng = Rng::new(29);
    let calls = submitted
        .iter()
        .enumerate()
        .map(|(elapsed, lanes)| {
            let seed = rng.next_u64();
            lanes
                .iter()
                .copied()
                .filter(|&lane| lane != 0 && lane != 5)
                .map(|lane| (lane, elapsed, seed))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(batch.controller.calls, calls);
    assert_eq!(
        batch.work(),
        Work {
            decisions: 6,
            environment_steps: 13,
            controller_queries: 11,
            controller_batches: 6,
            dynamics_batches: 6,
        }
    );
}

#[test]
fn a_failed_single_survivor_keeps_its_original_error_index() {
    let controller = Probe {
        illegal_after: Some(3),
        ..Probe::default()
    };
    let mut batch = Options::new(controller, 0.5, limit(8)).unwrap();
    let inputs = [1, 2, 6, 1].map(|n| Input::new(at(0), 2, 3).with_remaining(limit(n)));
    let error = batch.run_batch(inputs, |requests, out| {
        for q in requests {
            out.push(step(q.observation, q.action)?);
        }
        Ok::<_, Infallible>(())
    });
    assert_eq!(error, Err(Error::Unavailable { lane: 2 }));
    assert_eq!(batch.work().environment_steps, 7);
    assert_eq!(batch.work().controller_queries, 8);
}

#[test]
fn policy_batches_preserve_append_order_and_check_each_eligible_termination_once() {
    for mask in 0u32..32 {
        let checks = RefCell::new(Vec::new());
        let mut option = PolicyOption {
            id: 2,
            policy: Actor::default(),
            initiate: |_: &Obs| true,
            terminate: |c: &Call<'_, usize>| {
                checks.borrow_mut().push(c.lane);
                mask & (1 << c.lane) != 0
            },
        };
        let states = [0, 1, 2, 3, 4].map(at);
        let calls = states
            .iter()
            .enumerate()
            .map(|(lane, observation)| Call {
                lane,
                observation,
                option: &2,
                elapsed: 1,
                seed: lane as u64 + 31,
            })
            .collect::<Vec<_>>();
        let mut got = vec![Command::Interrupt];
        option.commands(&calls, &mut got).unwrap();
        let mut live = Vec::new();
        let mut expected = vec![Command::Interrupt];
        for call in &calls {
            expected.push(if mask & (1 << call.lane) != 0 {
                Command::Finish
            } else {
                live.push(call.lane);
                Command::Act((Rng::new(call.seed).next_u64() & 1) as usize)
            });
        }
        assert_eq!(*checks.borrow(), [0, 1, 2, 3, 4]);
        assert_eq!(got, expected);
        if live.is_empty() {
            assert!(option.policy.0.is_empty());
        } else {
            assert_eq!(option.policy.0, [live]);
        }
    }
}

#[test]
fn stochastic_termination_leaves_both_policy_actions_available_after_continuation() {
    let actor = PolicyOption {
        id: 2,
        policy: Actor::default(),
        initiate: |_: &Obs| true,
        terminate: |call: &Call<'_, usize>| {
            assert_eq!(call.elapsed, 1);
            // Actor also reads the first bit. Sharing its seed would force
            // every surviving second action to be zero.
            Rng::new(call.seed).next_u64() & 1 != 0
        },
    };
    let mut batch = Options::new(actor, 0.5, limit(2)).unwrap();
    let mut scalar = batch.clone();
    let inputs = (0..64).map(|seed| Input::new(at(0), 2, seed));
    let expected = inputs
        .clone()
        .map(|input| scalar.run(input, step).unwrap())
        .collect::<Vec<_>>();
    let got = batch
        .run_batch(inputs, |requests, out| {
            for q in requests {
                out.push(step(q.observation, q.action)?);
            }
            Ok::<_, Infallible>(())
        })
        .unwrap();
    assert_eq!(got, expected);

    let mut seen = std::collections::BTreeSet::new();
    for (seed, outcome) in (0..).zip(got) {
        let mut roots = Rng::new(seed);
        let mut action = || (Rng::new(roots.next_u64()).next_u64() & 1) as usize;
        let first = step(&at(0), &action()).unwrap();
        let candidate = action();
        let continued = outcome.info.stop == Stop::Limit;
        seen.insert((continued, candidate));
        let (duration, score, tail) = if continued {
            let second = step(&first.observation, &candidate).unwrap();
            (
                2,
                first.reward + second.reward,
                second.backup(0.5).apply(8.),
            )
        } else {
            assert_eq!(outcome.info.stop, Stop::Finished);
            (1, first.reward, 8.)
        };
        assert_eq!(outcome.info.duration.get(), duration);
        assert_eq!(outcome.info.reward_sum, score);
        assert_eq!(
            outcome.next.backup(0.5).apply(8.),
            first.backup(0.5).apply(tail)
        );
    }
    assert_eq!(seen.len(), 4);
}

fn last_seed<E: Env>(env: &OptionEnv<E, Probe>) -> u64 {
    env.options
        .controller
        .calls
        .last()
        .unwrap()
        .last()
        .unwrap()
        .2
}

#[test]
fn option_draws_match_for_reused_and_fresh_evaluation_environments() {
    use crate::rl::{EpisodeStart, PerLane, evaluate_batch_with, evaluate_with};

    fn choose(s: &Obs, rng: &mut Rng) -> Result<Decision<usize>, Infallible> {
        let primitive = s.state == 0 && rng.next_u64() & 1 == 0;
        Ok(Decision::new(if primitive { 0 } else { 2 }))
    }

    let make = || {
        Options::new(Probe::default(), 0.5, limit(3))
            .unwrap()
            .environment(Counter::default(), 17)
    };
    let mut draws = Vec::new();
    let expected = evaluate_with(make(), &mut choose, 19, 23, 3, |env, _, _| {
        draws.push(last_seed(env));
    })
    .unwrap();
    // One or two decisions per episode. Batch compaction changes the order
    // in which trials finish, but each start owns its option draws.
    for steps in [1, 2] {
        assert!(expected.episodes().iter().any(|e| e.steps == steps));
    }
    for width in [1, 2, 7, 32] {
        let mut actor = PerLane::new(|_| choose);
        let mut seeds = vec![0; draws.len()];
        let actual = evaluate_batch_with(
            make,
            &mut actor,
            19,
            draws.len(),
            3,
            width,
            |i, env, _, _| *seeds.get_mut(i).unwrap() = last_seed(env),
        )
        .unwrap();
        assert_eq!(seeds, draws);
        assert_eq!(actual, expected);
    }
    for (start, row) in EpisodeStart::sequence(19).zip(expected.episodes()) {
        assert_eq!(start.evaluate(make(), &mut choose, 3).unwrap(), *row);
    }
}

#[test]
fn replaying_a_reset_restores_all_option_draws_after_unequal_episodes() {
    let signal = Arc::new(AtomicBool::new(false));
    let mut env = Options::new(Probe::default(), 1., limit(1))
        .unwrap()
        .with_interrupt(signal.clone())
        .environment(Counter::default(), 17);
    let mut rng = Rng::new(73);
    let mut expected = Vec::new();
    for length in [3, 1, 2, 3] {
        // This task consumes no randomness. Reusing the generator therefore
        // supplies the same episode start each time.
        env.reset(&mut rng).unwrap();
        if length == 1 {
            signal.store(true, Ordering::Relaxed);
            assert_eq!(env.step(&2, &mut rng), Err(Error::Cancelled));
            signal.store(false, Ordering::Relaxed);
        }
        for index in 0..length {
            env.step(&2, &mut rng).unwrap();
            if index == expected.len() {
                expected.push(last_seed(&env));
            }
            assert_eq!(expected.get(index), Some(&last_seed(&env)));
        }
    }
    assert_eq!(rng, Rng::new(73));
    assert_ne!(expected.first(), expected.last());
}

#[test]
fn inner_option_draws_do_not_advance_policy_or_dynamics_streams() {
    let env = Options::new(Probe::default(), 0.5, limit(1))
        .unwrap()
        .environment(Counter::default(), 19);
    let mut wrapped = Runner::new(env, 19);
    let mut bare = Runner::new(Counter::default(), 19);
    let choose = |action: usize| {
        move |_: &Obs, rng: &mut Rng| {
            Ok::<_, Infallible>(Decision {
                action,
                info: rng.next_u64(),
            })
        }
    };
    for _ in 0..12 {
        let a = wrapped.step(&mut choose(2)).unwrap();
        let b = bare.step(&mut choose(0)).unwrap();
        assert_eq!(a.info, b.info);
        let a = wrapped.state();
        let b = bare.state();
        assert_eq!(a.resets, b.resets);
        assert_eq!(a.actions, b.actions);
        assert_eq!(a.dynamics, b.dynamics);
    }
}

#[test]
fn reset_uses_the_whole_stream_state_and_leaves_all_draws_to_the_task() {
    let first = |seed, mut reset: Rng, count| {
        let mut reference = reset.clone();
        let task = Counter::default().reset_with(|task, rng| {
            for _ in 0..count {
                assert_eq!(rng.next_u64(), reference.next_u64());
            }
            task.reset(rng)
        });
        let mut env = Options::new(Probe::default(), 0.5, limit(1))
            .unwrap()
            .environment(task, seed);
        env.reset(&mut reset).unwrap();
        env.step(&2, &mut reset).unwrap();
        let draw = last_seed(&env);
        drop(env);
        assert_eq!(reset, reference);
        draw
    };
    let reset = Rng::from_state([1, 2, 3, 4]).unwrap();
    let peer = Rng::from_state([1, 3, 2, 4]).unwrap();
    assert_eq!(reset.clone().next_u64(), peer.clone().next_u64());
    let base = first(0, reset.clone(), 0);
    assert_eq!(base, first(0, reset.clone(), 7));
    assert_ne!(base, first(1, reset, 0));
    assert_ne!(base, first(0, peer, 0));
    // A direct XOR of these two inputs would cancel for every trial.
    let mut distinct = std::collections::BTreeSet::new();
    for index in 0..16 {
        let stream = Rng::new(index);
        let seed = stream.clone().next_u64();
        assert!(distinct.insert(first(seed, stream, 0)));
    }
}
