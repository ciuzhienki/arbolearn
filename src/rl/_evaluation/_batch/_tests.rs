use super::*;
use crate::rl::{BatchError, BatchInput, Decision, Step, evaluate_with};
use std::collections::HashMap;

#[derive(Default)]
struct Task {
    id: u64,
    elapsed: usize,
    len: usize,
    broken: bool,
}

impl Env for Task {
    type Observation = (u64, usize);
    type Action = f64;
    type Reward = f64;
    type Error = &'static str;
    fn reset(&mut self, rng: &mut Rng) -> Result<(u64, usize), Self::Error> {
        self.id = rng.next_u64();
        self.len = rng.index(13).unwrap() + 1;
        self.elapsed = 0;
        Ok((self.id, self.elapsed))
    }
    fn step(
        &mut self,
        action: &f64,
        rng: &mut Rng,
    ) -> Result<Step<Self::Observation>, Self::Error> {
        self.elapsed += 1;
        let observation = (self.id, self.elapsed);
        let r = if self.broken {
            f64::NAN
        } else {
            action + rng.open01()
        };
        Ok(if self.elapsed == self.len {
            Step::terminal(observation, r)
        } else {
            Step::new(observation, r)
        })
    }
}

#[derive(Default)]
struct Memory {
    states: HashMap<usize, (u64, usize)>,
    calls: usize,
    fail: bool,
}
impl BatchPolicy<(u64, usize)> for Memory {
    type Action = f64;
    type Info = ();
    type Error = &'static str;
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<(u64, usize)>],
    ) -> Result<Vec<Decision<f64>>, Self::Error> {
        if self.fail {
            return Err("offline");
        }
        self.calls += 1;
        let mut out = Vec::new();
        for item in inputs {
            let (id, t) = *item.observation();
            let slot = item.lane();
            if item.first() {
                assert_eq!(t, 0);
            } else {
                assert_eq!(self.states[&slot], (id, t - 1));
            }
            self.states.insert(slot, (id, t));
            out.push(Decision::new(item.parts().1.open01()));
        }
        Ok(out)
    }
}

#[test]
fn widths_and_compaction_preserve_each_trial_and_its_memory() {
    let mut reference = Vec::new();
    let expected = evaluate_with(
        Task::default(),
        &mut |_: &(u64, usize), rng: &mut Rng| Ok::<_, &'static str>(Decision::new(rng.open01())),
        65,
        73,
        9,
        |env, _, row| reference.push((env.id, row.next.observation, row.action)),
    )
    .unwrap();
    assert!(expected.truncated() > 0 && expected.truncated() < 73);
    for width in [1, 2, 7, 19, 73, usize::MAX] {
        let mut actor = Memory::default();
        let mut completion = Vec::new();
        let actual = evaluate_batch_with(
            Task::default,
            &mut actor,
            65,
            73,
            9,
            width,
            |i, env, _, row| {
                assert_eq!(reference[i], (env.id, row.next.observation, row.action));
                completion.push(i);
            },
        )
        .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual.seed(), 65);
        assert_eq!(actual.max_steps(), 9);
        let paired = actual.paired_rewards(&expected).unwrap();
        assert_eq!(paired.equal, 73);
        assert_eq!(paired.standard_error, Some(0.0));
        completion.sort_unstable();
        assert!(completion.into_iter().eq(0..73));
        assert_eq!(actor.states.len(), width.min(73));
        if width >= 73 {
            assert_eq!(actor.calls, 9);
        }
        if width == 1 {
            assert_eq!(
                actor.calls,
                expected.episodes().iter().map(|e| e.steps).sum()
            );
        }
    }
}

#[test]
fn invalid_counts_and_failed_inference_return_no_partial_report() {
    let mut actor = Memory::default();
    for (n, limit, width) in [(0, 2, 2), (2, 0, 2), (2, 2, 0)] {
        assert_eq!(
            evaluate_batch(Task::default, &mut actor, 0, n, limit, width),
            Err(EvalError::EmptyBudget)
        );
    }
    assert_eq!(
        evaluate_batch(
            || Task {
                broken: true,
                ..Default::default()
            },
            &mut actor,
            5,
            2,
            2,
            2
        ),
        Err(EvalError::NonFiniteReward)
    );
    actor.fail = true;
    assert_eq!(
        evaluate_batch(Task::default, &mut actor, 0, 2, 2, 2),
        Err(EvalError::Batch(BatchError::Policy("offline")))
    );
}

#[test]
fn scalar_policies_reset_independently_when_a_batch_shrinks() {
    use crate::rl::{PerLane, Policy, evaluate};
    #[derive(Default)]
    struct Scalar {
        last: Option<(u64, usize)>,
        resets: usize,
    }
    impl Policy<(u64, usize)> for Scalar {
        type Action = f64;
        type Info = ();
        type Error = ();
        fn reset(&mut self) {
            self.last = None;
            self.resets += 1;
        }
        fn act(&mut self, &(id, step): &(u64, usize), rng: &mut Rng) -> Result<Decision<f64>, ()> {
            assert_eq!(
                self.last,
                step.checked_sub(1).map(|previous| (id, previous))
            );
            self.last = Some((id, step));
            Ok(Decision::new(rng.open01() + step as f64))
        }
    }
    let expected = evaluate(Task::default(), &mut Scalar::default(), 975, 81, 8).unwrap();
    for width in [1, 8, 30, 100] {
        let mut actor = PerLane::new(|_| Scalar::default());
        let actual = evaluate_batch(Task::default, &mut actor, 975, 81, 8, width).unwrap();
        assert_eq!(actual, expected);
        let count = width.min(81);
        assert_eq!(
            (0..count)
                .map(|i| actor.policy(i).unwrap().resets)
                .sum::<usize>(),
            81
        );
        assert!(actor.policy(count).is_none());
    }
}

#[test]
fn individual_starts_reproduce_each_random_reset_policy_and_transition() {
    let mut policy = |_: &(u64, usize), draws: &mut Rng| Ok::<_, ()>(Decision::new(draws.open01()));
    let expected = crate::rl::evaluate(Task::default(), &mut policy, 65, 25, 3).unwrap();
    let mut starts = EpisodeStart::sequence(65).take(25).collect::<Vec<_>>();
    assert_eq!(starts.len(), expected.episodes().len());
    for (start, episode) in starts.iter().zip(expected.episodes()).rev() {
        assert_eq!(
            start.evaluate(Task::default(), &mut policy, 3).unwrap(),
            *episode
        );
        assert_eq!(
            start.evaluate(Task::default(), &mut policy, 3).unwrap(),
            *episode
        );
    }
    let last = starts.pop().unwrap();
    assert!(matches!(
        last.evaluate(Task::default(), &mut policy, 0),
        Err(EvalError::EmptyBudget)
    ));
    assert!(matches!(
        last.evaluate(
            Task {
                broken: true,
                ..Default::default()
            },
            &mut policy,
            2
        ),
        Err(EvalError::NonFiniteReward)
    ));
}

#[test]
fn reviewing_complete_batches_preserves_every_lane_and_charges_every_step() {
    for width in [1, 2, 7, 19, 73, usize::MAX] {
        let mut reference = Memory::default();
        let mut completed = Vec::new();
        let report = evaluate_batch_with(
            Task::default,
            &mut reference,
            65,
            73,
            9,
            width,
            |episode, _, result, _| completed.push((episode, *result)),
        )
        .unwrap();
        let mut actor = Memory::default();
        let mut batches = Vec::new();
        let actual = evaluate_batch_until(
            Task::default,
            &mut actor,
            65,
            73,
            9,
            width,
            |calls, results| {
                batches.push((calls, results.to_vec()));
                ControlFlow::<()>::Continue(())
            },
        )
        .unwrap();
        assert_eq!(reference.calls, batches.len());
        assert_eq!(actor.states, reference.states);
        assert!(completed.iter().eq(batches.iter().flat_map(|(_, r)| r)));
        assert_eq!(
            batches.iter().map(|(n, _)| *n).sum::<usize>(),
            report.episodes().iter().map(|e| e.steps).sum::<usize>()
        );
        assert_eq!(actual, ControlFlow::Continue(report));

        // Stopping must preserve the original inference widths right through the final batch.
        for stop in [1, batches.len().div_ceil(2), batches.len()] {
            let mut actor = Memory::default();
            let mut paid = 0;
            let flow = evaluate_batch_until(
                Task::default,
                &mut actor,
                65,
                73,
                9,
                width,
                |calls, results| {
                    let (expected, completed) = &batches[paid];
                    assert_eq!((calls, results), (*expected, completed.as_slice()));
                    paid += 1;
                    if paid == stop {
                        ControlFlow::Break(paid)
                    } else {
                        ControlFlow::Continue(())
                    }
                },
            )
            .unwrap();
            assert_eq!(flow, ControlFlow::Break(stop));
            assert_eq!(actor.calls, stop);
        }
    }
}

#[test]
fn completed_batches_are_checked_before_stopping_or_replacing_lanes() {
    let mut made = 0;
    let mut reviewed = 0;
    let result = evaluate_batch_until(
        || {
            made += 1;
            Task::default()
        },
        &mut Memory::default(),
        4,
        30,
        1,
        3,
        |rows, done| {
            reviewed += 1;
            assert_eq!(rows, 3);
            assert!(done.iter().map(|(i, _)| *i).eq(0..3));
            ControlFlow::Break("settled")
        },
    );
    assert_eq!(result, Ok(ControlFlow::Break("settled")));
    assert_eq!((made, reviewed), (3, 1));

    let mut created = 0;
    let mut checked = false;
    let invalid = evaluate_batch_until(
        || {
            created += 1;
            Task {
                broken: created == 3,
                ..Default::default()
            }
        },
        &mut Memory::default(),
        4,
        30,
        1,
        3,
        |_, _| {
            checked = true;
            ControlFlow::Break(())
        },
    );
    assert_eq!(invalid, Err(EvalError::NonFiniteReward));
    assert!(!checked);
    assert_eq!(created, 3);
}

#[test]
fn start_specific_bounds_follow_episode_indices_even_when_a_shorter_trial_finishes_first() {
    use crate::rl::{PerLane, Simulator};
    use crate::root::BoundedReturns;
    let mut next = 0;
    let task = || {
        let start = next;
        next += 1;
        Simulator::new(
            move |_| Ok::<_, ()>(start),
            |state, _: &(), _| {
                Ok(match *state {
                    0 => Step::new(2, 0.),
                    1 => Step::terminal(1, 0.),
                    _ => Step::terminal(2, 10.),
                })
            },
        )
    };
    let mut actor = PerLane::new(|_| |_: &i32, _: &mut Rng| Ok::<_, ()>(Decision::new(())));
    let mut scores = [
        BoundedReturns::uniform(2, (1., 1.)).unwrap(),
        BoundedReturns::from_bounds(&[(0., 10.), (0., 1.)]).unwrap(),
    ];
    let mut waiting = [None; 2];
    let mut order = Vec::new();
    let mut cursor = 0;
    let result = evaluate_batch_until(task, &mut actor, 9, 2, 2, 2, |_, done| {
        for &(i, ep) in done {
            order.push(i);
            waiting[i] = Some(ep.reward);
        }
        while let Some(&Some(score)) = waiting.get(cursor) {
            scores[1].observe(score).unwrap();
            cursor += 1;
        }
        match BoundedReturns::settled_slot(&scores) {
            Some(i) => ControlFlow::Break(i),
            None => ControlFlow::Continue(()),
        }
    })
    .unwrap();
    assert_eq!(order, [1, 0]);
    assert_eq!(result, ControlFlow::Break(1));
}
