//! The same nested decisions must score identically in a runner and in simulation.

use super::*;

fn program(id: usize, child: usize, length: usize) -> Options<Sequences> {
    let mut seq = Sequences::default();
    seq.insert(id, std::iter::repeat_n(child, length)).unwrap();
    Options::new(seq, 0.5, limit(4)).unwrap()
}

fn primitive(obs: &Obs) -> (Step<Obs>, Continuation) {
    let reward = [2., 4.][obs.state % 2];
    (
        Step::new(at(obs.state + 1), reward),
        Continuation::new(reward),
    )
}

#[test]
fn equal_seeds_at_different_depths_keep_distinct_replayable_policy_streams() {
    let actor = PolicyOption {
        id: 2,
        policy: Actor::default(),
        initiate: |_: &Obs| true,
        terminate: |_: &Call<'_, usize>| false,
    };
    let root = Options::new(actor.clone(), 0.5, limit(1)).unwrap();
    let child = root.nested(actor.clone(), limit(1));
    let grandchild = child.nested(actor, limit(1));
    let detached = grandchild
        .clone()
        .with_interrupt(Arc::new(AtomicBool::new(false)));
    // The first action bits at depths 0, 1 and 2 form 000 through 111
    // in this order. Resetting admission also restores the root stream.
    let seeds = [3, 12, 6, 14, 1, 20, 34, 0];
    for (bit, mut layer) in [(2, root), (1, child), (0, grandchild), (2, detached)] {
        let inputs = seeds.map(|seed| Input::new(at(0), 2, seed));
        let scalar = inputs.clone().map(|input| layer.run(input, step).unwrap());
        let batch = layer
            .run_batch(inputs, |requests, rows| {
                for q in requests {
                    rows.push(step(q.observation, q.action)?);
                }
                Ok::<_, Infallible>(())
            })
            .unwrap();
        assert_eq!(batch, scalar);
        for (i, result) in batch.iter().enumerate() {
            let action = (i >> bit) & 1;
            assert_eq!(result.next, step(&at(0), &action).unwrap());
        }
    }
}

#[test]
fn delegating_on_the_first_bit_does_not_force_the_child_to_take_its_second_action() {
    struct Gate(usize, [usize; 2]);
    impl Controller<usize> for Gate {
        type Error = Infallible;

        fn offer(&self, _: &Obs, ids: &mut Vec<usize>) {
            ids.push(self.0);
        }

        fn commands(
            &mut self,
            calls: &[Call<'_, usize>],
            out: &mut Vec<Command<usize>>,
        ) -> Result<(), Infallible> {
            let [left, right] = self.1;
            out.extend(calls.iter().map(|c| {
                let bit = Rng::new(c.seed).next_u64() & 1;
                Command::Act(if bit == 0 { left } else { right })
            }));
            Ok(())
        }
    }

    // Only a one bit delegates to the next controller. Reusing the
    // parent's draw would eliminate actions 2 and 0 entirely.
    let root = Options::new(Gate(6, [3, 5]), 0.5, limit(1)).unwrap();
    let middle = root.nested(Gate(5, [2, 4]), limit(1));
    let inner = middle.nested(Gate(4, [0, 1]), limit(1));
    let task = crate::rl::Simulator::new(
        |_| Ok::<_, Infallible>(Discrete::new(0, [0, 1, 2, 3])),
        |_: &Obs, &a: &usize, _| Ok(Step::terminal(Discrete::new(1, []), a as f64)),
    );
    let mut env = root.environment(middle.environment(inner.environment(task, 7), 7), 7);
    for (reset, expected) in [(5, 3.), (3, 2.), (7, 0.), (2, 1.), (7, 0.)] {
        let mut rng = Rng::new(reset);
        env.reset(&mut rng).unwrap();
        let row = env.step(&6, &mut rng).unwrap();
        assert_eq!(row.reward, expected);
        assert_eq!(row.end, End::Terminated);
        assert_eq!(rng, Rng::new(reset));
    }
}

#[test]
fn nested_scalar_batch_and_environment_share_returns_scores_and_local_clocks() {
    let mut inner = program(2, 0, 2);
    let mut outer = program(3, 2, 2);
    let start = inner.menu(at(0)).unwrap();
    let inputs = [
        Input::new(start.clone(), 2, 0),
        Input::new(start.clone(), 3, 0).with_limit(limit(1)),
        Input::new(start.clone(), 3, 0).with_remaining(limit(1)),
        Input::new(start, 3, 0),
    ];
    // The inner menu is primitive to the outer controller. Only the inner
    // executor receives the underlying task menu.
    let child = |obs: &Obs, &action: &usize| Input::new(at(obs.state), action, 0);
    let expected = inputs.clone().map(|input| {
        let mut simulator = inner.clone();
        outer
            .clone()
            .run_scored(input, |s, a| {
                let (row, score) = simulator
                    .run_scored(child(s, a), |obs, _| Ok::<_, Infallible>(primitive(obs)))
                    .unwrap();
                let next = row.next.map_observation(|obs| simulator.menu(obs).unwrap());
                Ok::<_, Infallible>((next, score))
            })
            .unwrap()
    });
    let mut submitted = Vec::new();
    let batch = outer
        .run_batch_scored(inputs, |requests, out| {
            submitted.push(requests.iter().map(|q| q.lane).collect::<Vec<_>>());
            let inputs = requests.iter().map(|q| child(q.observation, q.action));
            let rows = inner
                .run_batch_scored(inputs, |requests, out| {
                    out.extend(requests.iter().map(|q| primitive(q.observation)));
                    Ok::<_, Infallible>(())
                })
                .unwrap();
            for (row, score) in rows {
                out.push((
                    row.next.map_observation(|obs| inner.menu(obs).unwrap()),
                    score,
                ));
            }
            Ok::<_, Infallible>(())
        })
        .unwrap();
    assert_eq!(batch, expected);
    assert_eq!(submitted, [vec![0, 1, 2, 3], vec![3]]);
    assert_eq!(outer.work().environment_steps, 5);
    assert_eq!(inner.work().environment_steps, 10);
    assert_eq!(
        expected.each_ref().map(|(r, _)| r.info.stop),
        [Stop::Primitive, Stop::Limit, Stop::Boundary, Stop::Finished]
    );
    assert_eq!(batch[1].0.next.end, End::Continuing);
    assert_eq!(batch[2].0.next.end, End::Truncated);
    for (row, score) in &batch[..3] {
        assert_eq!(row.info.duration, limit(1));
        assert_eq!((row.info.reward_sum, score.value()), (6., 6.));
        assert_eq!(row.next.backup(0.5).apply(8.), 6.);
    }

    let (row, score) = &batch[3];
    assert_eq!((row.next.reward, row.next.discount), (5., 0.125));
    assert_eq!(row.next.backup(0.5).apply(8.), 5.5);
    assert_eq!((row.info.reward_sum, score.value()), (12., 12.));
    let task = crate::rl::Simulator::new(
        |_| Ok::<_, Infallible>(at(0)),
        |obs: &Obs, _: &usize, _| Ok(primitive(obs).0),
    );
    let mut env = outer.clone().environment(inner.environment(task, 7), 9);
    let mut rng = Rng::new(5);
    env.reset(&mut rng).unwrap();
    let result = env.step(&3, &mut rng).unwrap();
    assert_eq!(
        result,
        row.next
            .clone()
            .map_observation(|obs| outer.menu(obs).unwrap())
    );
    assert_eq!(env.last(), Some(&row.info));
    assert_eq!(env.step_reward_sum(), Some(*score));
    assert_eq!((env.elapsed(), env.inner.elapsed()), (2, 4));
}

#[test]
fn a_shared_signal_keeps_the_last_inner_score_and_yields_to_termination() {
    for terminal in [false, true] {
        let signal = Arc::new(AtomicBool::new(false));
        let mut outer = program(3, 2, 2).with_interrupt(signal.clone());
        let mut inner = outer.nested(program(2, 0, 3).controller, limit(4));
        let input = Input::new(inner.menu(at(0)).unwrap(), 3, 7);
        let rows = outer
            .run_batch_scored([input], |requests, out| {
                let input = Input::new(at(0), *requests[0].action, 9);
                let (row, score) = inner
                    .run_scored(input, |obs, _| {
                        let (mut step, score) = primitive(obs);
                        if obs.state == 1 {
                            signal.store(true, Ordering::Relaxed);
                            if terminal {
                                step = Step::terminal(Discrete::new(2, []), step.reward);
                            }
                        }
                        Ok::<_, Infallible>((step, score))
                    })
                    .unwrap();
                out.push((
                    row.next.map_observation(|obs| inner.menu(obs).unwrap()),
                    score,
                ));
                Ok::<_, Infallible>(())
            })
            .unwrap();
        let (row, score) = &rows[0];
        let (stop, end, value) = if terminal {
            (Stop::Boundary, End::Terminated, 4.)
        } else {
            (Stop::Interrupted, End::Continuing, 6.)
        };
        assert_eq!((row.info.stop, row.next.end), (stop, end));
        assert_eq!((row.next.reward, score.value()), (4., 6.));
        assert_eq!(row.next.backup(0.5).apply(8.), value);
        assert_eq!(outer.work().environment_steps, 1);
        assert_eq!(inner.work().environment_steps, 2);
    }
}

#[test]
fn an_inner_score_carries_its_correction_and_is_checked_even_on_a_terminal() {
    let m = 2f64.powi(54);
    let mut inner = program(2, 0, 2);
    let mut outer = program(3, 2, 2);
    let input = Input::new(inner.menu(at(0)).unwrap(), 3, 0);
    let (row, score) = outer
        .run_scored(input.clone(), |s, &a| {
            let (row, score) = inner
                .run_scored(Input::new(at(s.state), a, 0), |obs, _| {
                    let next = match obs.state {
                        0 => Step::new(at(1), m),
                        1 => Step::new(at(2), 1.),
                        _ => Step::terminal(Discrete::new(3, []), -m),
                    };
                    let score = Continuation::new(next.reward);
                    Ok::<_, Infallible>((next, score))
                })
                .unwrap();
            Ok::<_, Infallible>((
                row.next.map_observation(|obs| inner.menu(obs).unwrap()),
                score,
            ))
        })
        .unwrap();
    assert_eq!((row.info.reward_sum, score.value()), (1., 1.));
    let bad = outer.run_scored(input, |_, _| {
        Ok::<_, Infallible>((Step::terminal(at(1), 0.), Continuation::new(f64::NAN)))
    });
    assert_eq!(bad, Err(Error::Return(returns::Error::NonFinite)));
}

#[test]
fn interruption_between_dispatch_and_child_admission_preserves_the_prefix() {
    for (at_step, truncate) in [(0, false), (2, false), (2, true)] {
        let signal = Arc::new(AtomicBool::new(false));
        let mut outer = program(3, 2, 2).with_interrupt(signal.clone());
        let mut inner = outer.nested(program(2, 0, 2).controller, limit(2));
        let input = Input::new(inner.menu(at(0)).unwrap(), 3, 0);
        let (outcome, score) = outer
            .run_scored(input, |s, &a| {
                if s.state == at_step {
                    signal.store(true, Ordering::Relaxed);
                }
                let (row, total) = inner
                    .run_scored(Input::new(at(s.state), a, 1), |obs, _| {
                        let (mut next, raw) = primitive(obs);
                        if truncate && obs.state == at_step {
                            next.end = End::Truncated;
                        }
                        Ok::<_, Infallible>((next, raw))
                    })
                    .unwrap();
                Ok::<_, Infallible>((
                    row.next.map_observation(|obs| inner.menu(obs).unwrap()),
                    total,
                ))
            })
            .unwrap();
        let (reward, discount, raw) = if at_step == 0 {
            (2., 1., 2.)
        } else {
            (4.5, 0.25, 8.)
        };
        assert_eq!(
            (outcome.next.reward, outcome.next.discount, score.value()),
            (reward, discount, raw)
        );
        assert_eq!(outcome.info.duration.get(), 1 + at_step / 2);
        assert_eq!(inner.work().environment_steps, (at_step + 1) as u64);
        assert_eq!(
            outcome.info.stop,
            if truncate {
                Stop::Boundary
            } else {
                Stop::Interrupted
            }
        );
        assert_eq!(
            outcome.next.end,
            if truncate {
                End::Truncated
            } else {
                End::Continuing
            }
        );
    }
}

#[test]
fn only_the_parent_can_cancel_an_admitted_chain_before_any_movement() {
    struct Dispatch(Arc<AtomicBool>);
    impl Controller<usize> for Dispatch {
        type Error = Infallible;
        fn offer(&self, _: &Obs, out: &mut Vec<usize>) {
            out.push(3);
        }
        fn commands(
            &mut self,
            calls: &[Call<'_, usize>],
            out: &mut Vec<Command<usize>>,
        ) -> Result<(), Infallible> {
            self.0.store(true, Ordering::Relaxed);
            out.extend(calls.iter().map(|_| Command::Act(2)));
            Ok(())
        }
    }

    let signal = Arc::new(AtomicBool::new(true));
    let outer = Options::new(Dispatch(signal.clone()), 0.5, limit(2))
        .unwrap()
        .with_interrupt(signal.clone());
    let child = outer.nested(program(2, 0, 3).controller, limit(3));
    let task = crate::rl::Simulator::new(
        |_| Ok::<_, Infallible>(at(0)),
        |obs: &Obs, _: &usize, _| Ok(primitive(obs).0),
    );
    let mut env = outer.environment(child.environment(task, 9), 11);
    let mut rng = Rng::new(6);
    env.reset(&mut rng).unwrap();
    assert!(matches!(env.step(&3, &mut rng), Err(Error::Cancelled)));
    assert_eq!((env.elapsed(), env.inner.elapsed()), (0, 0));
    signal.store(false, Ordering::Relaxed);
    let prefix = env.step(&3, &mut rng).unwrap();
    assert_eq!((prefix.reward, prefix.discount), (2., 1.));
    assert_eq!((env.elapsed(), env.inner.elapsed()), (1, 1));
    assert_eq!(env.last().unwrap().stop, Stop::Interrupted);
    assert_eq!(env.inner.last().unwrap().stop, Stop::Interrupted);
    signal.store(false, Ordering::Relaxed);
    assert_eq!(env.step(&0, &mut rng).unwrap().reward, 4.);
}
