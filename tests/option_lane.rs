//! A policy bound to a lane must survive compaction of other lanes.
#![cfg(feature = "rl")]

use arbolearn::{
    rl::{
        BatchError, BatchInput, BatchPolicy, Decision, Discrete, End, PerLane, Step,
        options::{
            Call, Combined, Command, Controller, Input, Options, Outcome, PolicyOption, Sequences,
            Stop,
        },
    },
    rng::Rng,
};
use std::{cell::RefCell, convert::Infallible, num::NonZeroUsize};

type View = Discrete<usize, usize>;

fn limit(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn at(lane: usize) -> View {
    View::new(lane, [0, 1])
}

// Only lane zero changes. Each slot has its own policy. Both slots are legal actions.
fn run(first: usize, horizon: usize, finish: usize) -> (Outcome<View>, Vec<(usize, u64)>) {
    let seen = RefCell::new(Vec::new());
    let log = &seen;
    let policy = PerLane::new(move |slot| {
        move |view: &View, rng: &mut Rng| {
            let draw = rng.next_u64();
            if view.state == 1 {
                log.borrow_mut().push((slot, draw));
            }
            Ok::<_, Infallible>(Decision::new(slot))
        }
    });
    let inner = PolicyOption {
        id: 2,
        policy,
        initiate: |_: &View| true,
        terminate: |c: &Call<'_, usize>| c.lane == 0 && c.elapsed == finish,
    };
    let mut fixed = Sequences::default();
    fixed.insert(3, [0, 0]).unwrap();
    let skills = Combined::new(fixed, inner).unwrap();
    let mut options = Options::new(skills, 0.5, limit(4)).unwrap();
    let inputs = [
        Input::new(at(0), first, 9).with_remaining(limit(horizon)),
        Input::new(at(1), 2, 19).with_remaining(limit(3)),
    ];
    let rows = options
        .run_batch(inputs, |requests, output| {
            for request in requests {
                output.push(Step::new(
                    request.observation.clone(),
                    *request.action as f64,
                ));
            }
            Ok::<_, Infallible>(())
        })
        .unwrap();
    let calls = seen.borrow().clone();
    (rows[1].clone(), calls)
}

#[test]
fn an_earlier_deadline_cannot_change_another_lanes_policy_or_score() {
    let (expected, draws) = run(2, 3, 4);
    assert_eq!(expected.info.stop, Stop::Boundary);
    assert_eq!(expected.info.duration.get(), 3);
    assert_eq!(expected.info.reward_sum, 3.);
    assert_eq!(
        (
            expected.next.end,
            expected.next.reward,
            expected.next.discount
        ),
        (End::Truncated, 1.75, 0.25)
    );
    let mut stream = Rng::new(19);
    for &(slot, draw) in &draws {
        assert_eq!(slot, 1);
        assert_eq!(draw, Rng::new(stream.next_u64()).next_u64());
    }
    for case @ (action, horizon, finish) in [
        (2, 1, 4),
        (2, 2, 4), // Same controller, shorter external horizon.
        (2, 3, 1),
        (2, 3, 2), // The controller terminates lane zero early.
        (0, 3, 4),
        (3, 3, 4), // Primitive and fixed-program siblings.
    ] {
        let (row, got) = run(action, horizon, finish);
        assert_eq!(
            got.iter().map(|t| t.1).collect::<Vec<_>>(),
            draws.iter().map(|t| t.1).collect::<Vec<_>>(),
            "{case:?}"
        );
        assert_eq!(row, expected, "{case:?}: {got:?}");
        assert_eq!(got, draws, "{case:?}");
    }
}

#[derive(Default)]
struct Retry(Vec<Vec<(usize, bool, u64)>>);

impl BatchPolicy<View> for Retry {
    type Action = usize;
    type Info = ();
    type Error = &'static str;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<View>],
    ) -> Result<Vec<Decision<usize>>, Self::Error> {
        self.0.push(
            inputs
                .iter_mut()
                .map(|row| (row.lane(), row.first(), row.parts().1.next_u64()))
                .collect(),
        );
        match self.0.len() {
            1 => inputs.reverse(),
            2 => return Ok(Vec::new()),
            3 => return Err("retry"),
            _ => (),
        }
        Ok(inputs.iter().map(|i| Decision::new(i.lane() % 2)).collect())
    }
}

#[test]
fn sparse_retries_validate_order_count_and_policy_without_changing_draws() {
    let mut option = PolicyOption {
        id: 2,
        policy: Retry::default(),
        initiate: |_: &View| true,
        terminate: |c: &Call<'_, usize>| c.lane == 7,
    };
    let views = [at(4), at(7), at(11)];
    let calls = views.each_ref().map(|observation| Call {
        observation,
        lane: observation.state,
        seed: observation.state as u64 + 9,
        option: &2,
        elapsed: 1,
    });
    let mut commands = vec![Command::Interrupt];
    for expected in [
        BatchError::Order,
        BatchError::Count {
            expected: 2,
            received: 0,
        },
        BatchError::Policy("retry"),
    ] {
        assert_eq!(option.commands(&calls, &mut commands), Err(expected));
        assert_eq!(commands, [Command::Interrupt]);
    }
    option.commands(&calls, &mut commands).unwrap();
    assert_eq!(
        commands,
        [
            Command::Interrupt,
            Command::Act(0),
            Command::Finish,
            Command::Act(1)
        ]
    );
    assert_eq!(option.policy.0.len(), 4);
    for attempt in &option.policy.0 {
        assert_eq!(
            attempt,
            &[
                (4, true, Rng::new(13).next_u64()),
                (11, true, Rng::new(20).next_u64())
            ]
        );
    }
}

// A model can cache both limits in the parent handle. Two identical backed-up edges can still need different kinds of successor.
#[cfg(feature = "search")]
#[test]
fn a_replanning_limit_keeps_a_live_child_in_the_same_batch_as_a_deadline() {
    use arbolearn::{
        model::{Evaluator, Input as Query, Prediction},
        rl::planning::Deterministic,
    };
    type Clock = (usize, usize); // episode steps left, steps per decision
    let mut plans = Sequences::default();
    plans.insert(2, [0, 0, 0, 0]).unwrap();
    let mut options = Options::new(plans, 0.5, limit(4)).unwrap();
    let mut model = Deterministic::batched(
        0.5,
        |batch: &[Query<&Clock, usize>]| {
            let inputs = batch.iter().map(|q| {
                let (left, cap) = *q.parent;
                Input::new(Discrete::new(*q.parent, [0, 1]), q.action, 9)
                    .with_remaining(limit(left))
                    .with_limit(limit(cap))
            });
            let rows = options
                .run_batch(inputs, |requests, out| {
                    for request in requests {
                        let (left, cap) = request.observation.state;
                        let obs = Discrete::new((left - 1, cap), [0, 1]);
                        out.push(Step::new(obs, if *request.action == 0 { 1. } else { 3. }));
                    }
                    Ok::<_, Infallible>(())
                })
                .unwrap();
            Ok::<_, Infallible>(
                rows.into_iter()
                    .map(|row| row.next.map_observation(|obs| options.menu(obs).unwrap()))
                    .collect(),
            )
        },
        |_| 4.,
    )
    .unwrap();
    let batch = [(&(3, 2), 2), (&(2, 4), 2), (&(3, 1), 2), (&(2, 2), 1)]
        .map(|(parent, action)| Query { parent, action });
    let mut rows = Vec::new();
    model.evaluate_borrowed(&batch, &mut rows);
    assert_eq!(rows.len(), 4);
    let live = &rows[0];
    assert_eq!(live.action_value(), 2.5);
    assert_eq!(rows[1].action_value(), live.action_value());
    assert_eq!(rows[1].child, Prediction::Terminal(4.));
    assert_eq!(rows[2].child.handle(), Some(&(2, 1)));
    assert_eq!(rows[3].action_value(), 5.);
    let parent = live.child.handle().unwrap();
    assert_eq!(*parent, (1, 2));
    let mut next = Vec::new();
    model.evaluate_borrowed(&[Query { parent, action: 1 }], &mut next);
    assert_eq!(live.backup().apply(next[0].action_value()), 2.75);
    assert_eq!(next[0].child, Prediction::Terminal(4.));
    assert_eq!(options.work().environment_steps, 7);
}

fn library() -> arbolearn::rl::options::Skills<usize> {
    use arbolearn::rl::options::{Demonstration, Skills};
    let route = Demonstration {
        steps: vec![(0, 0), (1, 1)],
        end: 2,
        gain: 1.,
    };
    Skills::discover(&[route.clone(), route], [2]).unwrap()
}

#[test]
fn a_sibling_cannot_dispatch_a_skill_id_as_a_primitive() {
    use arbolearn::rl::options::{Error, Invalid, Work};
    let skill = library();
    for reject in [false, true] {
        let bad = PolicyOption {
            id: 3,
            policy: PerLane::new(move |_| {
                move |_: &View, _: &mut Rng| {
                    if reject {
                        Err("rejected")
                    } else {
                        Ok(Decision::new(2))
                    }
                }
            }),
            initiate: |_: &View| true,
            terminate: |_: &Call<'_, usize>| false,
        };
        let pair = Combined::new(&skill, bad).unwrap();
        let mut options = Options::new(pair, 0.5, limit(2)).unwrap();
        assert_eq!(
            options.menu(View::new(0, [0, 1, 2])),
            Err(Invalid::Collision)
        );
        assert_eq!(options.menu(at(0)).unwrap().actions, [0, 1, 2, 3]);
        let inputs = [0, 2, 3].map(|a| Input::new(at(0), a, 5));
        assert_eq!(options.work_bound(&inputs).unwrap().environment_steps, 5);
        let result = options.run_batch(inputs, |_, _: &mut Vec<Step<View>>| {
            Err("unexpected dispatch")
        });
        if reject {
            assert!(matches!(result, Err(Error::Controller(_))));
        } else {
            assert!(matches!(result, Err(Error::Unavailable { lane: 2 })));
        }
        assert_eq!(
            options.work(),
            Work {
                decisions: 3,
                controller_batches: 1,
                controller_queries: 2,
                ..Work::default()
            }
        );
    }
}

#[cfg(feature = "search")]
#[test]
fn a_shared_interrupt_preserves_the_prefix_and_pays_for_a_second_skill_call() {
    use arbolearn::{
        rl::{
            Env, Simulator,
            options::{Error, Invalid, Work},
        },
        sampled::WorkRoot,
    };
    use std::{
        num::NonZeroU64,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
    };
    let skill = library();
    let mut twice = Sequences::default();
    twice.insert(3, [2, 2]).unwrap();
    // Option 2 must be a legal action of the inner environment to serve as a command of program 3.
    assert!(matches!(
        Combined::new(&skill, twice.clone()),
        Err(Invalid::Collision)
    ));
    let base = Options::new(&skill, 0.5, limit(2)).unwrap();
    let start = base.menu(at(0)).unwrap();
    let cost = |w: Work| {
        w.decisions
            .checked_add(w.controller_queries)?
            .checked_add(w.environment_steps)
    };
    let per_call = base
        .work_bound(&[Input::new(at(0), 2, 1)])
        .and_then(cost)
        .unwrap();
    for shared in [false, true] {
        let signal = Arc::new(AtomicBool::new(false));
        let mut ticks = 0;
        let task = Simulator::new(
            |_| Ok::<_, Infallible>(at(0)),
            |obs: &View, &action: &usize, _| {
                assert_eq!(action, obs.state);
                ticks += 1;
                if ticks == 2 {
                    signal.store(true, Ordering::Relaxed);
                }
                Ok(Step::new(at(1 - obs.state), 1.))
            },
        );
        let inner = base
            .clone()
            .with_interrupt(signal.clone())
            .environment(task, 7);
        let mut outer = Options::new(twice.clone(), 0.5, limit(2)).unwrap();
        if shared {
            outer = outer.with_interrupt(signal.clone());
        }
        // The target returns to state zero after two steps. Both invocations have the same upper bound.
        let quote = |action| {
            let bound = outer.work_bound(&[Input::new(start.clone(), action, 1)])?;
            NonZeroU64::new(
                cost(bound)?.checked_add(bound.environment_steps.checked_mul(per_call)?)?,
            )
        };
        let (first, retry) = (quote(3), quote(2));
        let mut env = outer.environment(inner, 11);
        let mut rng = Rng::new(5);
        env.reset(&mut rng).unwrap();
        let mut pool = WorkRoot::new([()], 15);
        let prefix = {
            let job = pool.allocate(|_| first).unwrap();
            let reply = env.step(&3, &mut rng);
            assert_eq!((env.elapsed(), env.inner.elapsed()), (1, 2));
            if shared {
                let step = reply.unwrap();
                assert_eq!(env.last().unwrap().stop, Stop::Interrupted);
                assert_eq!(env.last().unwrap().reward_sum, 2.);
                let used =
                    cost(env.options.work()).unwrap() + cost(env.inner.options.work()).unwrap();
                job.settle(NonZeroU64::new(used).unwrap(), 0.).unwrap();
                Some(step)
            } else {
                // The second call is cancelled at admission. Drop the incomplete job without fabricating a gain.
                assert!(matches!(reply, Err(Error::Dynamics(Error::Cancelled))));
                assert!(env.last().is_none());
                None
            }
        };
        let Some(prefix) = prefix else {
            assert_eq!(pool.remaining(), 0);
            assert_eq!(pool.branches().next().unwrap().0.visits, 0);
            continue;
        };
        assert_eq!(pool.remaining(), 7);
        signal.store(false, Ordering::Relaxed);
        let job = pool.allocate(|_| retry).unwrap();
        let suffix = env.step(&2, &mut rng).unwrap();
        assert_eq!((env.elapsed(), env.inner.elapsed()), (2, 4));
        assert_eq!(
            prefix.backup(0.5).apply(suffix.backup(0.5).apply(8.)),
            2.375
        );
        assert_eq!(cost(env.options.work()), Some(5));
        assert_eq!(cost(env.inner.options.work()), Some(10));
        job.observe(0.).unwrap();
        assert_eq!(pool.remaining(), 0);
    }
    assert_eq!(base.work(), Work::default());
}
