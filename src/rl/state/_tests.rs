use super::*;
use crate::rl::control::{Behavior, EpsilonGreedy, QTable, Update};
use crate::rl::evolution::{CemConfig, CrossEntropy, Error as CemError};
use crate::rl::returns::NStep;
use crate::rl::training::ReplayTrainer;
use crate::rl::{Discrete, Env, Runner, Step, Transition};

// The environment owns private state. It can reconstruct that state independently of the runner.
struct Process(u8);
type View = Discrete<u8, u8>;
type Row = Transition<View, u8, f64, Behavior>;

impl Env for Process {
    type Observation = View;
    type Action = u8;
    type Reward = f64;
    type Error = ();
    fn reset(&mut self, rng: &mut Rng) -> Result<View, ()> {
        self.0 = (rng.next_u64() % 5) as u8;
        Ok(Discrete::new(self.0, [1, 2]))
    }

    fn step(&mut self, &action: &u8, rng: &mut Rng) -> Result<Step<View>, ()> {
        self.0 = (self.0 + action + (rng.next_u64() % 3) as u8) % 9;
        let reward = f64::from(self.0) - rng.open01();
        if self.0 == 8 {
            Ok(Step::terminal(Discrete::new(self.0, []), reward))
        } else {
            Ok(Step::new(Discrete::new(self.0, [1, 2]), reward))
        }
    }
}

const CONFIG: ReplayConfig = ReplayConfig {
    capacity: 11,
    warmup: 6,
    every: 3,
    updates: 2,
    batch_size: 8,
};

struct Run {
    runner: Runner<Process>,
    learner: QTable<u8, u8>,
    queue: NStep<View, u8, f64, Behavior>,
    trainer: ReplayTrainer<Row>,
}

fn queue() -> NStep<View, u8, f64, Behavior> {
    NStep::new(NonZeroUsize::new(3).unwrap(), 0.95).unwrap()
}

impl Run {
    fn new() -> Self {
        Self {
            runner: Runner::new(Process(0), 943).with_time_limit(NonZeroUsize::new(5).unwrap()),
            learner: QTable::new(0.125).unwrap(),
            queue: queue(),
            trainer: ReplayTrainer::new(CONFIG, 782).unwrap(),
        }
    }

    fn advance(&mut self) -> (Row, Option<Vec<Update>>) {
        let row = self
            .runner
            .step(&mut self.learner.policy(EpsilonGreedy::new(0.25).unwrap()))
            .unwrap();
        self.trainer.extend(self.queue.push(row.clone()).unwrap());
        // Leave some updates pending at snapshots.
        let mut fit = self
            .learner
            .learner(0.1, 0.95, EpsilonGreedy::GREEDY)
            .unwrap();
        let update = self.trainer.update(&mut fit).unwrap();
        (row, update)
    }

    fn resume(&self) -> Self {
        let runner = Runner::from_state(Process(self.runner.env().0), self.runner.state()).unwrap();
        let mut learner = QTable::new(self.learner.initial()).unwrap();
        for (&s, &a, q) in self.learner.entries() {
            learner.set(s, a, q).unwrap();
        }
        let mut queue = NStep::new(self.queue.horizon(), self.queue.gamma()).unwrap();
        for row in self.queue.pending_rows() {
            assert!(queue.push(row.clone()).unwrap().is_empty());
        }
        let trainer =
            ReplayTrainer::from_state(self.trainer.state(), self.trainer.replay().iter().cloned())
                .unwrap();
        Self {
            runner,
            learner,
            queue,
            trainer,
        }
    }
}

#[test]
fn a_mid_episode_resume_recovers_the_exact_actions_samples_and_updates() {
    let mut continuous = Run::new();
    let mut paused = continuous.resume();
    let mut mid_episode = false;
    let mut backlog = false;
    for _ in 0..250 {
        assert_eq!(paused.advance(), continuous.advance());
        mid_episode |= paused.runner.current().is_some() && paused.queue.pending() > 0;
        backlog |= paused.trainer.pending() > 0 && paused.trainer.seen() > CONFIG.capacity as u64;
        paused = paused.resume();
        assert_eq!(paused.runner.state(), continuous.runner.state());
        assert_eq!(paused.trainer.state(), continuous.trainer.state());
        assert!(
            paused
                .trainer
                .replay()
                .iter()
                .eq(continuous.trainer.replay().iter())
        );
    }
    assert!(mid_episode && backlog);
}

#[test]
fn invalid_streams_counts_and_schedules_are_rejected() {
    let mut run = Run::new();
    for _ in 0..18 {
        run.advance();
    }
    let mut actor = run.runner.state();
    actor.dynamics = [0; 4];
    assert_eq!(
        Runner::from_state(Process(1), actor).err(),
        Some(ResumeError::Stream)
    );
    let mut actor = run.runner.state();
    actor.reset_policy = true;
    actor.elapsed = 1;
    assert_eq!(
        Runner::from_state(Process(1), actor).err(),
        Some(ResumeError::PolicyReset)
    );

    let state = run.trainer.state();
    let decode = |s| ReplayTrainer::from_state(s, 0..CONFIG.capacity).err();
    assert_eq!(decode(state), None);
    for n in [0, 10, 12] {
        assert_eq!(
            ReplayTrainer::from_state(state, 0..n).err(),
            Some(ResumeError::RowCount)
        );
    }
    assert_eq!(
        decode(ReplayState {
            sampling: [0; 4],
            ..state
        }),
        Some(ResumeError::Stream)
    );
    assert_eq!(
        decode(ReplayState {
            config: ReplayConfig { every: 0, ..CONFIG },
            ..state
        }),
        Some(ResumeError::ReplayConfig(ConfigError::ZeroCount))
    );
    for bad in [
        ReplayState {
            pending: state.pending + 1,
            ..state
        },
        ReplayState {
            remaining: 0,
            ..state
        },
        ReplayState {
            completed: u64::MAX,
            ..state
        },
    ] {
        assert_eq!(decode(bad), Some(ResumeError::Schedule));
    }
}

#[test]
fn replay_resumes_with_saturated_pending_calls_and_then_a_saturated_row_count() {
    let config = ReplayConfig {
        capacity: 1,
        warmup: 1,
        every: 2,
        updates: 4,
        batch_size: 1,
    };
    // After u64::MAX - 1 rows, 2 * (u64::MAX - 1) calls are due.
    // Without a learner the backlog has already saturated.
    let state = ReplayState {
        seen: u64::MAX - 1,
        pending: u64::MAX,
        ..ReplayTrainer::<()>::new(config, 7).unwrap().state()
    };
    let restore = |s| ReplayTrainer::from_state(s, [()]);
    for bad in [
        ReplayState {
            pending: u64::MAX - 1,
            ..state
        },
        ReplayState {
            completed: u64::MAX,
            ..state
        },
    ] {
        assert_eq!(restore(bad).err(), Some(ResumeError::Schedule));
    }
    let mut trainer = restore(state).unwrap();
    for remaining in [2, 1, 2] {
        trainer.push(());
        let saved = trainer.state();
        assert_eq!((saved.seen, saved.pending), (u64::MAX, u64::MAX));
        assert_eq!(saved.remaining, remaining);
        trainer = restore(saved).unwrap();
    }
    for remaining in [0, 3] {
        let bad = ReplayState {
            remaining,
            ..trainer.state()
        };
        assert_eq!(restore(bad).err(), Some(ResumeError::Schedule));
    }
}

#[test]
fn resuming_a_population_preserves_each_candidates_score_and_seed() {
    let config = CemConfig {
        population: 14,
        elite: 3,
        floor: 0.01,
    };
    let mut a = CrossEntropy::new([3.0, 0.2], 2.0, config, 441).unwrap();
    let score = |v: &[f64], _: u64| Ok::<_, ()>(-v[0].abs() - v[1].abs());
    a.step(score).unwrap();
    let mut b = CrossEntropy::from_state(a.state()).unwrap();
    for _ in 0..10 {
        assert_eq!(a.step(score), b.step(score));
    }
    let mut bad = a.state();
    bad.stream = [0; 4];
    assert_eq!(CrossEntropy::from_state(bad), Err(CemError::InvalidStream));
    let mut bad = a.state();
    bad.deviation.pop();
    assert_eq!(
        CrossEntropy::from_state(bad),
        Err(CemError::InvalidDeviation)
    );
}
