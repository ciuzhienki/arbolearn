use super::*;
use crate::rl::{Decision, End, Runner};
use crate::utility::ZeroSum;

#[derive(Clone, Debug, Default)]
struct Counter {
    tick: i32,
    rounds: i32,
}

impl Env for Counter {
    type Observation = i32;
    type Action = i32;
    type Reward = f64;
    type Error = &'static str;
    fn reset(&mut self, _: &mut Rng) -> Result<i32, Self::Error> {
        self.tick = 0;
        self.rounds += 1;
        Ok(-self.rounds)
    }
    fn step(&mut self, action: &i32, _: &mut Rng) -> Result<Step<i32>, Self::Error> {
        self.tick += 1;
        if *action == 0 && self.tick == 2 {
            return Err("second step");
        }
        let mut row = Step::new(self.tick, f64::from(self.tick * action));
        row.discount = if self.tick == 1 { 0.5 } else { 0.75 };
        if self.tick == 3 {
            row.end = if *action > 0 {
                End::Terminated
            } else {
                End::Truncated
            };
        }
        Ok(row)
    }
}

fn depth(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

#[test]
fn maps_preserve_the_policy_action_and_stack_only_within_an_episode() {
    let env = Counter::default()
        .map_action(|positive: &bool| if *positive { 2 } else { -2 })
        .map_reward(ZeroSum)
        .map_observation(|n| n.to_string())
        .stack(depth(3));
    let mut runner = Runner::new(env, 11);
    let mut actor = |_: &Vec<String>, _: &mut Rng| Ok::<_, ()>(Decision::new(true));
    let first = runner.step(&mut actor).unwrap();
    assert_eq!(first.observation, ["-1", "-1", "-1"]);
    assert_eq!(first.next.observation, ["-1", "-1", "1"]);
    assert!(first.action);
    assert_eq!(first.next.reward, ZeroSum(2.0));
    assert_eq!(first.next.discount, 0.5);
    runner.step(&mut actor).unwrap();
    let last = runner.step(&mut actor).unwrap().next;
    assert_eq!(last.end, End::Terminated);
    assert_eq!(last.observation, ["1", "2", "3"]);
    assert_eq!(last.reward, ZeroSum(6.0));
    assert_eq!(
        runner.step(&mut actor).unwrap().observation,
        ["-2", "-2", "-2"]
    );
}

#[test]
fn repeated_rewards_and_bootstraps_match_the_explicit_inner_steps() {
    let mut rng = Rng::new(9);
    let mut env = Counter::default()
        .map_reward(ZeroSum)
        .repeat(depth(9), 0.8)
        .unwrap();
    for action in [1, -1] {
        env.reset(&mut rng).unwrap();
        let row = env.step(&action, &mut rng).unwrap();
        let expected = 1.0 + 0.4 * 2.0 + 0.4 * 0.8 * 0.75 * 3.0;
        assert!((row.reward.0 - expected * f64::from(action)).abs() < 1e-12);
        assert_eq!(row.observation, 3);
        let tail = if action == 1 {
            0.0
        } else {
            0.8_f64.powi(3) * 0.5 * 0.75 * 0.75
        };
        assert!((0.8 * row.continuation() - tail).abs() < 1e-12);
        assert_eq!(
            row.end,
            if action == 1 {
                End::Terminated
            } else {
                End::Truncated
            }
        );
    }
    let mut env = Counter::default().repeat(depth(2), 0.5).unwrap();
    env.reset(&mut rng).unwrap();
    let row = env.step(&1, &mut rng).unwrap();
    assert_eq!(row.reward, 1.5);
    assert_eq!(row.continuation(), 0.1875);
    assert_eq!(row.end, End::Continuing);
    assert_eq!(env.step(&1, &mut rng).unwrap(), Step::terminal(3, 3.0));
}

#[test]
fn repetition_propagates_errors_and_keeps_a_valid_zero_discount() {
    assert_eq!(
        Counter::default().repeat(depth(1), f64::NAN).unwrap_err(),
        returns::Error::InvalidDiscount
    );
    let mut rng = Rng::new(42);
    let mut env = Counter::default().repeat(depth(6), 0.0).unwrap();
    env.reset(&mut rng).unwrap();
    assert_eq!(
        env.step(&0, &mut rng),
        Err(RepeatError::Environment("second step"))
    );
    env.reset(&mut rng).unwrap();
    let row = env.step(&-1, &mut rng).unwrap();
    assert_eq!(row.reward, -1.0);
    assert_eq!(row.observation, 3);
    assert_eq!(row.continuation(), 0.0);
    let mut env = Counter::default()
        .map_reward(|_| f64::MAX)
        .repeat(depth(8), 1.0)
        .unwrap();
    env.reset(&mut rng).unwrap();
    assert_eq!(
        env.step(&1, &mut rng),
        Err(RepeatError::Return(returns::Error::NonFinite))
    );
}

#[test]
fn a_saved_frame_window_continues_after_rebuilding_the_inner_task() {
    let mut rng = Rng::new(18);
    let mut live = Counter::default().stack(depth(3));
    assert!(FrameStack::from_history(Counter::default(), live.history().copied()).is_none());
    live.reset(&mut rng).unwrap();
    live.step(&1, &mut rng).unwrap();
    let mut resumed =
        FrameStack::from_history(live.inner.clone(), live.history().copied()).unwrap();
    for _ in 0..2 {
        assert_eq!(resumed.step(&1, &mut rng), live.step(&1, &mut rng));
    }
    assert_eq!(resumed.reset(&mut rng), live.reset(&mut rng));
}

#[test]
fn encoded_history_includes_real_feedback_and_resets_only_on_success() {
    let mut env = Counter::default().with_memory(0., |sum, previous, obs| {
        let action = previous.map(|(a, reward)| {
            *sum += *reward;
            *a
        });
        (obs, action, *sum)
    });
    let mut rng = Rng::new(14);
    assert_eq!(env.reset(&mut rng), Ok((-1, None, 0.)));
    let first = env.step(&2, &mut rng).unwrap();
    assert_eq!(first.observation, (1, Some(2), 2.));
    assert_eq!((first.reward, first.discount), (2., 0.5));
    let mut second = env.clone();
    assert_eq!(second.step(&0, &mut rng), Err("second step"));
    assert_eq!(second.memory, 2.);
    env.step(&-1, &mut rng).unwrap();
    let last = env.step(&-1, &mut rng).unwrap();
    assert_eq!(last.end, End::Truncated);
    assert_eq!(last.observation, (3, Some(-1), -3.));
    assert_eq!(env.reset(&mut rng), Ok((-2, None, 0.)));
    assert_eq!(second.memory, 2.);
}

#[test]
fn shaping_telescopes_until_an_actual_terminal_or_a_time_limit() {
    let phi = |&n: &i32| ZeroSum(2. * f64::from(n) - 1.);
    for bad in [-0.1, 1.1, f64::NAN] {
        assert!(matches!(
            Counter::default()
                .map_reward(ZeroSum)
                .shape_reward(bad, phi),
            Err(returns::Error::InvalidDiscount)
        ));
    }
    let mut rng = Rng::new(10);
    for gamma in [0., 0.5, 1.] {
        let mut raw = Counter::default().map_reward(ZeroSum);
        let mut env = raw.clone().shape_reward(gamma, phi).unwrap();
        for a in [2, -2] {
            let first = raw.reset(&mut rng).unwrap();
            assert_eq!(env.reset(&mut rng).unwrap(), first);
            assert_eq!(env.current, phi(&first));
            let mut base = crate::utility::Backup::identity();
            let mut shifted = base;
            for _ in 0..3 {
                let expected = raw.step(&a, &mut rng).unwrap();
                let actual = env.step(&a, &mut rng).unwrap();
                assert_eq!(actual.end, expected.end);
                assert_eq!(actual.discount, expected.discount);
                assert_eq!(actual.observation, expected.observation);
                base = base.then(expected.backup(gamma));
                shifted = shifted.then(actual.backup(gamma));
                assert_eq!(shifted, base.shaped(phi(&first), phi(&actual.observation)));
            }
            assert_eq!(env.current, if a > 0 { ZeroSum(0.) } else { phi(&3) });
        }
    }
}

#[test]
fn terminal_needs_no_potential_and_rejected_actions_do_not_change_the_baseline() {
    let mut rng = Rng::new(10);
    let mut env = Counter::default()
        .shape_reward(0.9, |&s| {
            assert_ne!(s, 3);
            f64::from(s)
        })
        .unwrap();
    env.reset(&mut rng).unwrap();
    env.step(&0, &mut rng).unwrap();
    assert_eq!(env.step(&0, &mut rng), Err("second step"));
    assert_eq!(env.current, 1.);
    env.reset(&mut rng).unwrap();
    for _ in 0..3 {
        env.step(&1, &mut rng).unwrap();
    }
    assert_eq!(env.current, 0.);
}

#[test]
fn a_repeated_action_preserves_a_small_intermediate_reward() {
    let m = 2f64.powi(54);
    let mut rng = Rng::new(18);
    let mut env = Counter::default()
        .map_reward(|v| {
            if v == 1. {
                3. * m
            } else if v == 2. {
                1.
            } else {
                -8. * m
            }
        })
        .repeat(depth(3), 1.)
        .unwrap();
    env.reset(&mut rng).unwrap();
    let target = env.step(&1, &mut rng).unwrap();
    assert_eq!(target.reward, 0.5);
    assert_eq!(target.discount, 0.);
    assert_eq!(target.end, End::Terminated);
}

#[test]
fn evaluation_sums_real_rewards_identically_with_and_without_batches() {
    use crate::rl::{PerLane, evaluate, evaluate_batch};
    let m = 2f64.powi(54);
    let env = || {
        Counter::default().map_reward(|v| {
            if v == 1. {
                m
            } else if v == 2. {
                1.
            } else {
                -m
            }
        })
    };
    let actor = |_: &i32, _: &mut Rng| Ok::<_, ()>(Decision::new(1));
    let mut single = actor;
    let scalar = evaluate(env(), &mut single, 17, 7, 4).unwrap();
    assert_eq!(scalar.mean_reward(), 1.);
    assert!(
        scalar
            .episodes()
            .iter()
            .all(|row| row.steps == 3 && row.reward == 1.)
    );
    for width in [1, 2, 3, 8] {
        let mut policy = PerLane::new(|_| actor);
        assert_eq!(
            evaluate_batch(env, &mut policy, 17, 7, 4, width).unwrap(),
            scalar
        );
    }
}

#[test]
fn custom_start_replaces_only_the_reset() -> Result<(), &'static str> {
    let mut rng = Rng::new(53);
    let mut reference = rng.clone();
    let mut env = Counter::default()
        .reset_with(|task, reset_rng| {
            task.tick = 1;
            task.rounds += 1;
            if task.rounds == 2 {
                return Err("no start");
            }
            Ok((reset_rng.next_u64() % 19) as i32)
        })
        .map_observation(|x| 10 * x);
    assert_eq!(
        env.reset(&mut rng)?,
        10 * (reference.next_u64() % 19) as i32
    );
    let first = env.step(&2, &mut rng)?;
    assert_eq!(
        (first.observation, first.reward, first.discount),
        (20, 4., 0.75)
    );
    assert_eq!(env.step(&1, &mut rng)?.end, End::Terminated);
    assert_eq!(env.reset(&mut rng), Err("no start"));
    assert_eq!(
        env.reset(&mut rng)?,
        10 * (reference.next_u64() % 19) as i32
    );
    assert_eq!(env.step(&0, &mut rng).err(), Some("second step"));
    Ok(())
}
