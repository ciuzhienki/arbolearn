use super::*;

// Set the shared flag inside a controller call, with no timing assumptions about other threads.
struct DuringInference {
    flag: Arc<AtomicBool>,
    after: usize,
    reply: Result<Option<Command<usize>>, &'static str>,
}

impl Controller<usize> for DuringInference {
    type Error = &'static str;

    fn offer(&self, _: &Obs, out: &mut Vec<usize>) {
        out.extend([2, 3]);
    }

    fn commands(
        &mut self,
        calls: &[Call<'_, usize>],
        out: &mut Vec<Command<usize>>,
    ) -> Result<(), Self::Error> {
        for call in calls {
            if call.elapsed == self.after {
                self.flag.store(true, Ordering::Relaxed);
                if *call.option == 3 {
                    out.push(Command::Finish);
                } else {
                    out.extend(self.reply?);
                }
            } else {
                out.push(Command::Act(1));
            }
        }
        Ok(())
    }
}

fn interrupt_after(after: usize) -> Options<DuringInference> {
    let flag = Arc::new(AtomicBool::new(false));
    let controller = DuringInference {
        flag: flag.clone(),
        after,
        reply: Ok(Some(Command::Act(1))),
    };
    Options::new(controller, 0.5, limit(8))
        .unwrap()
        .with_interrupt(flag)
}

#[test]
fn a_signal_during_inference_preserves_the_previous_prefix_including_its_bootstrap() {
    for after in 0..8 {
        let mut direct = interrupt_after(after);
        let flag = direct.controller.flag.clone();
        let input = Input::new(at(0), 2, 9);
        let row = direct
            .run(input.clone(), |s, a| {
                // A signal observed before the mandatory first step remains effective through that step.
                flag.store(false, Ordering::Relaxed);
                step(s, a)
            })
            .unwrap();
        let duration = after.max(1);
        let prefix = (0..duration).map(|s| step(&at(s), &1).unwrap());
        let raw = prefix.clone().map(|s| s.reward).sum::<f64>();
        let expected = prefix.rev().fold(7., |v, s| s.backup(0.5).apply(v));
        assert_eq!(row.info.stop, Stop::Interrupted);
        assert_eq!(row.info.duration.get(), duration);
        assert_eq!(row.info.reward_sum, raw);
        assert_eq!(row.next.observation, at(duration));
        assert_eq!(row.next.backup(0.5).apply(7.), expected);
        assert_eq!(direct.work().environment_steps, duration as u64);
        assert_eq!(direct.work().controller_queries, (after + 1) as u64);

        let mut single = interrupt_after(after);
        let batch = single
            .run_batch([input], |requests, out| {
                for q in requests {
                    out.push(step(q.observation, q.action)?);
                }
                Ok::<_, Infallible>(())
            })
            .unwrap();
        assert_eq!(batch, [row]);
        assert_eq!(single.work(), direct.work());
    }
}

#[test]
fn interrupted_inference_skips_the_entire_pending_dynamics_batch() {
    let inputs = [(0, 5), (2, 1), (2, 8), (3, 8), (2, 2), (2, 8)]
        .map(|(id, cap)| Input::new(at(0), id, 0).with_remaining(limit(cap)));
    let expected = inputs
        .clone()
        .map(|input| interrupt_after(2).run(input, step).unwrap());
    let mut batch = interrupt_after(2);
    let rows = batch
        .run_batch(inputs, |requests, out| {
            for q in requests {
                out.push(step(q.observation, q.action)?);
            }
            Ok::<_, Infallible>(())
        })
        .unwrap();
    assert_eq!(rows, expected);
    assert_eq!(
        rows.iter().map(|r| r.info.stop).collect::<Vec<_>>(),
        [
            Stop::Primitive,
            Stop::Boundary,
            Stop::Interrupted,
            Stop::Finished,
            Stop::Boundary,
            Stop::Interrupted,
        ]
    );
    assert_eq!(
        batch.work(),
        Work {
            decisions: 6,
            environment_steps: 10,
            controller_queries: 12,
            controller_batches: 3,
            dynamics_batches: 2,
        }
    );
}

#[test]
fn an_interrupt_does_not_hide_a_controller_error_or_an_illegal_command() {
    for (reply, expected) in [
        (Err("failed"), Error::Controller("failed")),
        (Ok(None), Error::Count),
        (Ok(Some(Command::Act(9))), Error::Unavailable { lane: 1 }),
    ] {
        let mut batch = interrupt_after(1);
        batch.controller.reply = reply;
        let inputs = [0, 2].map(|id| Input::new(at(0), id, 0));
        let rows = batch.run_batch(inputs, |requests, out| {
            for q in requests {
                out.push(step(q.observation, q.action)?);
            }
            Ok::<_, Infallible>(())
        });
        assert_eq!(rows, Err(expected));
        assert_eq!(batch.work().environment_steps, 2);
    }
    let mut first = interrupt_after(0);
    assert_eq!(
        first.run(Input::new(at(0), 3, 0), step),
        Err(Error::Empty { lane: 0 })
    );
    assert_eq!(first.work().environment_steps, 0);
}

#[test]
fn a_real_interrupted_option_leaves_the_next_primitive_to_the_outer_policy() {
    let mut env = interrupt_after(2).environment(Counter::default(), 5);
    let mut rng = Rng::new(0);
    env.reset(&mut rng).unwrap();
    let prefix = env.step(&2, &mut rng).unwrap();
    assert_eq!(prefix.end, End::Continuing);
    assert_eq!(env.last().unwrap().stop, Stop::Interrupted);
    assert_eq!(env.elapsed(), 2);
    assert_eq!(env.inner.0, 2);
    assert_eq!(env.step(&2, &mut rng), Err(Error::Cancelled));
    let next = env.step(&0, &mut rng).unwrap();
    assert_eq!(next.end, End::Truncated);
    assert_eq!(next.reward, 3.);
    assert_eq!(env.elapsed(), 3);
}

#[test]
fn external_stop_is_shared_across_a_batch_and_never_returns_an_empty_edge() {
    let flag = Arc::new(AtomicBool::new(true));
    let mut options = plans(0.5, 8).with_interrupt(flag.clone());
    assert_eq!(
        options.run(Input::new(at(0), 4, 0), step),
        Err(Error::Cancelled)
    );
    assert_eq!(options.work(), Work::default());
    assert_eq!(
        options
            .run(Input::new(at(0), 0, 0), step)
            .unwrap()
            .info
            .stop,
        Stop::Primitive
    );
    flag.store(false, Ordering::Relaxed);
    // Termination takes precedence over a simultaneous signal. The signal takes precedence over the limit.
    let inputs = [0, 3, 4].map(|a| Input::new(at(0), a, 0).with_limit(limit(2)));
    let rows = options
        .run_batch(inputs, |requests, out| {
            for q in requests {
                let mut next = step(q.observation, q.action)?;
                if next.observation.state == 2 {
                    flag.store(true, Ordering::Relaxed);
                    if q.lane == 2 {
                        next.end = End::Terminated;
                    }
                }
                out.push(next);
            }
            Ok::<_, Infallible>(())
        })
        .unwrap();
    let stops: Vec<_> = rows
        .iter()
        .map(|r| (r.info.stop, r.info.duration.get()))
        .collect();
    assert_eq!(
        stops,
        [
            (Stop::Primitive, 1),
            (Stop::Interrupted, 2),
            (Stop::Boundary, 2)
        ]
    );
    assert_eq!(rows.last().unwrap().next.continuation(), 0.);
}

#[test]
fn cancellation_rejects_all_mixed_lanes_before_any_of_them_move() {
    let flag = Arc::new(AtomicBool::new(true));
    let mut options = plans(0.5, 8).with_interrupt(flag.clone());
    for actions in [[0, 2], [2, 1]] {
        let inputs = actions.map(|a| Input::new(at(0), a, 0));
        let result = options.run_batch(inputs, |_, _: &mut Vec<Step<Obs>>| Err("moved"));
        assert_eq!(result, Err(Error::Cancelled));
        assert_eq!(options.work(), Work::default());
    }
    let move_all = |requests: &[Request<'_, usize>], out: &mut Vec<Step<Obs>>| {
        for q in requests {
            out.push(step(q.observation, q.action)?);
        }
        Ok::<_, Infallible>(())
    };
    let inputs = [0, 1].map(|a| Input::new(at(0), a, 0));
    let results = options.run_batch(inputs, move_all).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(options.work().environment_steps, 2);
    flag.store(false, Ordering::Relaxed);
    let inputs = [0, 2].map(|a| Input::new(at(1), a, 0));
    let results = options.run_batch(inputs, move_all).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(options.work().environment_steps, 5);
}

#[test]
fn a_direct_retry_preserves_the_episode_and_both_random_streams() {
    let flag = Arc::new(AtomicBool::new(true));
    for seed in 0..32 {
        let controller = PolicyOption {
            id: 2,
            policy: Actor::default(),
            initiate: |_: &Obs| true,
            terminate: |_: &Call<'_, usize>| false,
        };
        let mut env = Options::new(controller, 0.75, limit(8))
            .unwrap()
            .with_interrupt(flag.clone())
            .environment(Counter::default(), seed);
        let mut rng = Rng::new(3);
        env.reset(&mut rng).unwrap();
        env.step(&0, &mut rng).unwrap();
        let mut uninterrupted = env.clone();
        let mut reference = rng.clone();
        flag.store(true, Ordering::Relaxed);
        assert_eq!(env.step(&2, &mut rng), Err(Error::Cancelled));
        assert!(env.last().is_none());
        assert_eq!(env.inner.0, 1);
        assert_eq!(env.options.work(), uninterrupted.options.work());
        flag.store(false, Ordering::Relaxed);
        let next = env.step(&2, &mut rng).unwrap();
        assert_eq!(next, uninterrupted.step(&2, &mut reference).unwrap());
        assert_eq!(env.last(), uninterrupted.last());
        assert_eq!(rng, reference);
    }
}

#[test]
fn runner_resets_after_an_environment_error_even_after_cancellation() {
    let flag = Arc::new(AtomicBool::new(true));
    let env = plans(0.5, 8)
        .with_interrupt(flag.clone())
        .environment(Counter::default(), 11);
    let mut runner = Runner::new(env, 42);
    let mut primitive = |_: &Obs, _: &mut Rng| Ok::<_, Infallible>(Decision::new(0));
    let mut option = |_: &Obs, _: &mut Rng| Ok::<_, Infallible>(Decision::new(2));
    assert_eq!(
        runner.step(&mut primitive).unwrap().next.observation.state,
        1
    );
    assert!(matches!(
        runner.step(&mut option),
        Err(crate::rl::RunError::Step(Error::Cancelled))
    ));
    assert_eq!(runner.env().inner.0, 1);
    flag.store(false, Ordering::Relaxed);
    let retried = runner.step(&mut option).unwrap();
    assert_eq!(retried.observation.state, 0);
    assert_eq!(retried.next.observation.state, 2);
}

#[test]
fn independent_horizons_truncate_mixed_batches_inside_a_program() {
    let mut options = plans(0.5, 3);
    let inputs = [(0, 1), (4, 1), (4, 2), (4, 3), (4, 4), (4, 2)]
        .map(|(a, remaining)| Input::new(at(0), a, 3).with_remaining(limit(remaining)));
    let outputs = options
        .run_batch(inputs, |requests, out| {
            for r in requests {
                let mut next = step(r.observation, r.action)?;
                if r.lane == 5 && next.observation.state == 2 {
                    next.end = End::Terminated;
                }
                out.push(next);
            }
            Ok::<_, Infallible>(())
        })
        .unwrap();
    let facts: Vec<_> = outputs
        .iter()
        .map(|x| (x.info.duration.get(), x.info.stop, x.next.end))
        .collect();
    assert_eq!(
        facts,
        [
            (1, Stop::Boundary, End::Truncated),
            (1, Stop::Boundary, End::Truncated),
            (2, Stop::Boundary, End::Truncated),
            (3, Stop::Boundary, End::Truncated),
            (3, Stop::Limit, End::Continuing),
            (2, Stop::Boundary, End::Terminated),
        ]
    );
    assert_eq!(outputs[2].next.backup(0.5).discount, 0.5 * 0.5 * 0.5 * 0.75);
    assert_eq!(outputs[5].next.backup(0.5).discount, 0.);
    assert_eq!(options.work().environment_steps, 12);
}

#[test]
fn mixed_limits_return_control_before_the_episode_deadline() {
    let mut options = plans(0.5, 4);
    let inputs = [
        Input::new(at(0), 1, 7).with_limit(limit(1)),
        Input::new(at(0), 4, 7).with_limit(limit(1)),
        Input::new(at(0), 4, 7)
            .with_limit(limit(2))
            .with_remaining(limit(2)),
        Input::new(at(0), 4, 7)
            .with_remaining(limit(3))
            .with_limit(limit(2)),
        Input::new(at(0), 4, 7).with_limit(limit(9)),
    ];
    let mut order = Vec::new();
    let rows = options
        .run_batch(inputs, |requests, out| {
            order.push(requests.iter().map(|q| q.lane).collect::<Vec<_>>());
            for q in requests {
                out.push(step(q.observation, q.action)?);
            }
            Ok::<_, Infallible>(())
        })
        .unwrap();
    assert_eq!(
        order,
        [vec![0, 1, 2, 3, 4], vec![2, 3, 4], vec![4], vec![4]]
    );
    assert_eq!(options.work().controller_queries, 9);
    assert_eq!(options.work().environment_steps, 10);
    assert_eq!(rows[0].info.stop, Stop::Primitive);
    assert_eq!(rows[1].info.stop, Stop::Limit);
    assert_eq!(rows[2].info.stop, Stop::Boundary);
    assert_eq!(rows[2].next.end, End::Truncated);
    assert_eq!(rows[4].info.stop, Stop::Limit);

    // At the next decision, choose the third primitive directly. The option would also choose action 1.
    let prefix = &rows[3];
    assert_eq!(prefix.info.stop, Stop::Limit);
    assert_eq!(prefix.next.end, End::Continuing);
    assert_eq!(prefix.info.duration.get(), 2);
    let action = Input::new(prefix.next.observation.clone(), 1, 8).with_remaining(limit(1));
    let last = options.run(action, step).unwrap();
    let whole = plans(0.5, 4)
        .run(Input::new(at(0), 4, 7).with_remaining(limit(3)), step)
        .unwrap();
    assert_eq!(last.next.end, End::Truncated);
    assert_eq!(last.next.observation, whole.next.observation);
    assert_eq!(
        prefix.info.reward_sum + last.info.reward_sum,
        whole.info.reward_sum
    );
    assert_eq!(
        prefix
            .next
            .backup(0.5)
            .apply(last.next.backup(0.5).apply(7.)),
        whole.next.backup(0.5).apply(7.)
    );
}

#[test]
fn primitive_horizon_is_independent_of_the_runner_decision_limit() {
    let env = plans(0.5, 8)
        .environment(Counter::default(), 4)
        .with_primitive_limit(limit(2));
    let mut runner = Runner::new(env, 8).with_time_limit(limit(3));
    let mut primitive = |_: &Obs, _: &mut Rng| Ok::<_, Infallible>(Decision::new(0));
    let mut option = |_: &Obs, _: &mut Rng| Ok::<_, Infallible>(Decision::new(4));
    assert_eq!(
        runner.step(&mut primitive).unwrap().next.end,
        End::Continuing
    );
    let last = runner.step(&mut option).unwrap().next;
    assert_eq!(last.end, End::Truncated);
    assert!(last.observation.actions.contains(&4));
    assert_eq!(runner.env().last().unwrap().duration.get(), 1);
    assert_eq!(runner.env().elapsed(), 2);
    let full = runner.step(&mut option).unwrap();
    assert_eq!(full.observation.state, 0);
    assert_eq!(full.next.end, End::Truncated);
    assert_eq!(runner.env().last().unwrap().duration.get(), 2);
    assert_eq!(runner.env().elapsed(), 2);
    assert_eq!(runner.env().options.work().environment_steps, 4);
}

#[test]
fn single_lane_batch_and_direct_execution_agree_on_work_and_output() {
    for action in 0..=4 {
        for horizon in 1..=8 {
            let mut direct = plans(0.75, 6);
            let mut batch = direct.clone();
            let input = Input::new(at(0), action, 42).with_remaining(limit(horizon));
            let expected = direct.run(input.clone(), step).unwrap();
            let got = batch
                .run_batch([input], |calls, out| {
                    let [request] = calls else {
                        return Err("unexpected batch length");
                    };
                    assert_eq!(request.lane, 0);
                    assert!(out.is_empty());
                    out.push(step(request.observation, request.action).unwrap());
                    Ok(())
                })
                .unwrap();
            assert_eq!(got, [expected]);
            assert_eq!(direct.work(), batch.work());
        }
    }
    let mut batch = plans(0.75, 6);
    let result = batch.run_batch([Input::new(at(0), 2, 42)], |_, _: &mut Vec<Step<Obs>>| {
        Err("bad")
    });
    assert_eq!(result, Err(Error::Dynamics("bad")));
    assert_eq!(batch.work().environment_steps, 1);
}
