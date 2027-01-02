use crate::rl::{Decision, End, Env, EpisodeStart, EvalError, Policy, RunError, Step};
use crate::rng::Rng;
use crate::utility::Continuation;
use std::cell::Cell;
use std::mem::discriminant;

#[derive(Default)]
struct Calls {
    resets: Cell<usize>,
    steps: Cell<usize>,
    fork: Cell<Option<usize>>,
}

struct Task<'a> {
    calls: &'a Calls,
    state: u64,
}

impl Calls {
    fn task(&self) -> Task<'_> {
        Task {
            calls: self,
            state: 0,
        }
    }
}

impl Clone for Task<'_> {
    fn clone(&self) -> Self {
        let at = self.calls.steps.get();
        assert_eq!(self.calls.fork.replace(Some(at)), None);
        Self { ..*self }
    }
}

// The label distinguishes commands with identical effects in paired_by.
#[derive(PartialEq)]
enum Action {
    Go(bool),
    Turn,
    Stop,
    Invalid,
}

impl Env for Task<'_> {
    type Observation = u64;
    type Action = Action;
    type Reward = f64;
    type Error = ();

    fn reset(&mut self, rng: &mut Rng) -> Result<u64, ()> {
        self.calls.resets.set(self.calls.resets.get() + 1);
        self.state = rng.next_u64();
        Ok(self.state)
    }

    fn step(&mut self, action: &Action, rng: &mut Rng) -> Result<Step<u64>, ()> {
        self.calls.steps.set(self.calls.steps.get() + 1);
        if *action == Action::Invalid {
            return Err(());
        }
        self.state =
            self.state.rotate_left(9) ^ rng.next_u64() ^ u64::from(*action == Action::Turn);
        let mut step = Step::new(self.state, 0.);
        step.discount = 0.;
        if *action == Action::Stop {
            step.end = End::Terminated;
        }
        Ok(step)
    }

    fn step_reward_sum(&self) -> Option<Continuation<f64>> {
        Some(Continuation::new((self.state % 997 + 1) as f64))
    }
}

// Each controller has its own memory, draw count and decision info type.
#[derive(Debug, Default, PartialEq)]
struct Actor<const N: usize> {
    turn: Option<usize>,
    resets: usize,
    trace: Vec<(u64, [u64; N])>,
}

impl<const N: usize> Policy<u64> for Actor<N> {
    type Action = Action;
    type Info = [u64; N];
    type Error = u8;

    fn reset(&mut self) {
        self.resets += 1;
        self.trace.clear();
    }

    fn act(&mut self, &obs: &u64, rng: &mut Rng) -> Result<Decision<Action, Self::Info>, u8> {
        let t = self.trace.len();
        let action = match self.turn {
            Some(turn) if t == turn => Action::Turn,
            Some(turn) if t == turn + 2 => Action::Stop,
            _ => Action::Go(false),
        };
        let info = std::array::from_fn(|_| rng.next_u64());
        self.trace.push((obs, info));
        Ok(Decision { action, info })
    }
}

#[test]
fn both_streams_and_final_memories_match_independent_episodes() {
    let start = EpisodeStart::sequence(712).nth(3).unwrap();
    for split in [0, 2, 5, 6] {
        let turning = || Actor::<3> {
            turn: Some(split),
            ..Actor::default()
        };
        let (mut left, mut right) = (Actor::<1>::default(), turning());
        let calls = Calls::default();
        let pair = start
            .paired(calls.task(), &mut left, &mut right, 6)
            .unwrap();
        let (mut a, mut b) = (Actor::<1>::default(), turning());
        let first = start.evaluate(Calls::default().task(), &mut a, 6).unwrap();
        let second = start.evaluate(Calls::default().task(), &mut b, 6).unwrap();
        assert_eq!(pair.episodes, [first, second]);
        assert_eq!((left, right), (a, b));
        assert_eq!(pair.common_steps, split);
        assert_eq!(calls.resets.get(), 1);
        assert_eq!(calls.steps.get(), first.steps + second.steps - split);
        assert_eq!(calls.fork.get(), (split < 6).then_some(split));
    }
}

#[test]
fn equivalent_commands_share_steps_until_a_terminal_split_at_the_limit() {
    let calls = Calls::default();
    let start = EpisodeStart::sequence(84).next().unwrap();
    let mut left = Actor::<1>::default();
    let mut t = 0;
    let mut right = |_: &u64, _: &mut Rng| {
        t += 1;
        let action = if t == 3 {
            Action::Stop
        } else {
            Action::Go(true)
        };
        Ok::<_, u8>(Decision::new(action))
    };
    let same = |a: &Action, b: &Action| discriminant(a) == discriminant(b);
    let pair = start
        .paired_by(calls.task(), &mut left, &mut right, 3, same)
        .unwrap();
    assert_eq!(pair.common_steps, 2);
    assert_eq!(calls.fork.get(), Some(2));
    assert_eq!(calls.steps.get(), 4);
    assert_eq!(
        pair.episodes.map(|e| e.end),
        [End::Truncated, End::Terminated]
    );
}

#[test]
fn a_rejected_proposal_prevents_the_step_and_branch_errors_abort_the_pair() {
    let calls = Calls::default();
    let start = EpisodeStart::sequence(9).next().unwrap();
    let run = |limit, proposal: Result<(), u8>| {
        let mut right = |_: &u64, _: &mut Rng| proposal.map(|()| Decision::new(Action::Invalid));
        start
            .paired(calls.task(), &mut Actor::<1>::default(), &mut right, limit)
            .unwrap_err()
    };
    assert_eq!(run(0, Ok(())), EvalError::EmptyBudget);
    assert_eq!(calls.resets.get(), 0);
    assert_eq!(run(1, Err(7)), EvalError::Interaction(RunError::Policy(7)));
    assert_eq!(calls.steps.get(), 0);
    assert_eq!(calls.fork.get(), None);
    assert_eq!(run(1, Ok(())), EvalError::Interaction(RunError::Step(())));
}
