use super::*;

mod _batch;
use crate::rl::{Decision, EvalError, Step, evaluate};
use std::convert::Infallible;

// A live process. It has a continuous action and deliberately cannot be cloned.
#[derive(Default)]
struct Process {
    starts: usize,
    steps: usize,
    done: Option<End>,
    fail_reset: bool,
    fail_move: bool,
    discount: f64,
}

impl Env for Process {
    type Observation = u64;
    type Action = f64;
    type Reward = f64;
    type Error = &'static str;

    fn reset(&mut self, rng: &mut Rng) -> Result<u64, Self::Error> {
        self.starts += 1;
        if self.fail_reset {
            self.fail_reset = false;
            return Err("offline");
        }
        Ok(rng.next_u64())
    }

    fn step(&mut self, action: &f64, rng: &mut Rng) -> Result<Step<u64>, Self::Error> {
        self.steps += 1;
        if self.fail_move {
            self.fail_move = false;
            return Err("stopped");
        }
        Ok(Step {
            observation: rng.next_u64(),
            reward: -*action,
            end: self.done.unwrap_or(End::Continuing),
            discount: self.discount,
        })
    }
}

#[derive(Default)]
struct Controller {
    starts: usize,
    calls: usize,
    reject: bool,
    extra: usize,
}

impl Policy<u64> for Controller {
    type Action = f64;
    type Info = (u64, usize);
    type Error = u64;

    fn reset(&mut self) {
        self.starts += 1;
        self.calls = 0;
    }

    fn act(&mut self, obs: &u64, rng: &mut Rng) -> Result<Decision<f64, Self::Info>, u64> {
        for _ in 0..self.extra {
            rng.next_u64();
        }
        let word = rng.next_u64();
        if self.reject {
            self.reject = false;
            return Err(word);
        }
        self.calls += 1;
        Ok(Decision {
            action: *obs as f64,
            info: (word, self.calls),
        })
    }
}

#[test]
fn boundaries_save_the_final_observation_and_reset_recurrent_memory_once() {
    for end in [End::Continuing, End::Terminated, End::Truncated] {
        let process = Process {
            discount: 0.6,
            ..Process::default()
        };
        let mut runner = Runner::new(process, 40).with_time_limit(NonZeroUsize::new(2).unwrap());
        let mut policy = Controller::default();
        assert_eq!(runner.current(), None);
        let first = runner.step(&mut policy).unwrap();
        assert_eq!(first.next.end, End::Continuing);
        assert_eq!(runner.current(), Some(&first.next.observation));
        runner.env.done = Some(end);
        let last = runner.step(&mut policy).unwrap();
        assert_eq!(last.next.reward, -(first.next.observation as f64));
        assert_eq!(last.info.1, 2);
        assert_eq!(runner.elapsed(), 2);
        assert_eq!(runner.current(), None);
        assert!(last.next.end.done());
        if end == End::Terminated {
            assert_eq!(last.next.end, end);
            assert_eq!(last.next.continuation(), 0.0);
        } else {
            assert_eq!(last.next.end, End::Truncated);
            assert_eq!(last.next.continuation(), 0.6);
        }
        assert_eq!(runner.env().starts, 1);
        let fresh = runner.step(&mut policy).unwrap();
        assert_ne!(last.next.observation, fresh.observation);
        assert_eq!(fresh.info.1, 1);
        assert_eq!(policy.starts, 2);
        assert_eq!(runner.into_env().steps, 3);
    }
}

#[test]
fn policy_draws_and_episode_length_do_not_change_future_tasks() {
    let mut short = Runner::new(Process::default(), 39).with_time_limit(NonZeroUsize::MIN);
    let mut long =
        Runner::new(Process::default(), 39).with_time_limit(NonZeroUsize::new(3).unwrap());
    let mut a = Controller::default();
    let mut b = Controller {
        extra: 6,
        ..Controller::default()
    };
    for _ in 0..8 {
        let x = short.step(&mut a).unwrap();
        let y = long.step(&mut b).unwrap();
        assert_eq!(x.observation, y.observation);
        assert_eq!(x.next.observation, y.next.observation);
        assert_ne!(x.info, y.info);
        long.step(&mut b).unwrap();
        long.step(&mut b).unwrap();
    }
}

#[test]
fn rejection_retains_the_observation_and_action_rng() {
    let mut runner = Runner::new(Process::default(), 99);
    let mut policy = Controller {
        reject: true,
        ..Controller::default()
    };
    let Err(RunError::Policy(draw)) = runner.step(&mut policy) else {
        panic!()
    };
    let obs = *runner.current().unwrap();
    assert_eq!(runner.env().steps, 0);
    let next = runner.step(&mut policy).unwrap();
    assert_eq!(next.info, (draw, 1));
    assert_eq!(next.observation, obs);
    assert_eq!(policy.starts, 1);
}

#[test]
fn a_failed_step_never_pairs_a_stale_observation_with_a_later_reward() {
    let process = Process {
        fail_reset: true,
        fail_move: true,
        discount: f64::NAN,
        ..Process::default()
    };
    let mut runner = Runner::new(process, 111);
    let mut act = |_: &u64, _: &mut Rng| Ok::<_, Infallible>(Decision::new(0.125));
    assert_eq!(runner.step(&mut act), Err(RunError::Reset("offline")));
    assert_eq!(runner.step(&mut act), Err(RunError::Step("stopped")));
    for invalid in [f64::NAN, -0.01, 1.01] {
        runner.env.discount = invalid;
        assert_eq!(runner.step(&mut act), Err(RunError::InvalidDiscount));
        assert_eq!(runner.current(), None);
    }
    runner.env.discount = 1.0;
    let row = runner.step(&mut act).unwrap();
    assert_eq!(row.next.reward, -0.125);
    assert_eq!(runner.env().starts, 6);
}

#[test]
fn evaluation_checks_budgets_and_keeps_truncated_episodes() {
    let mut act = |_: &u64, _: &mut Rng| Ok::<_, Infallible>(Decision::new(0.125));
    for (episodes, max_steps) in [(0, 2), (1, 0)] {
        assert_eq!(
            evaluate(Process::default(), &mut act, 2, episodes, max_steps),
            Err(EvalError::EmptyBudget)
        );
    }
    let mut policy = act;
    let report = evaluate(Process::default(), &mut policy, 2, 8, 3).unwrap();
    assert_eq!(report.mean_length(), 3.0);
    assert_eq!(report.truncated(), 8);
    assert_eq!(report.mean_reward(), -0.375);
    assert_eq!(report.episodes().len(), 8);
    let broken = Process {
        fail_move: true,
        ..Process::default()
    };
    assert_eq!(
        evaluate(broken, &mut policy, 2, 1, 3),
        Err(EvalError::Interaction(RunError::Step("stopped")))
    );
    let mut invalid = |_: &u64, _: &mut Rng| Ok::<_, Infallible>(Decision::new(f64::INFINITY));
    assert_eq!(
        evaluate(Process::default(), &mut invalid, 2, 1, 3),
        Err(EvalError::NonFiniteReward)
    );
}

#[test]
fn a_metric_observes_the_last_action_before_each_reset() {
    let mut ends = Vec::new();
    let mut policy = Controller::default();
    let report = crate::rl::evaluate_with(
        Process::default(),
        &mut policy,
        2,
        5,
        3,
        |env, episode, row| {
            assert_eq!(episode.steps, 3);
            assert_eq!(row.next.end, End::Truncated);
            ends.push((env.starts, env.steps, *episode));
        },
    )
    .unwrap();
    for (i, (start, steps, episode)) in ends.iter().enumerate() {
        assert_eq!((*start, *steps), (i + 1, (i + 1) * 3));
        assert_eq!(episode, &report.episodes()[i]);
    }
    assert_eq!(ends.len(), 5);
}
