use super::*;
use crate::rl::Step;
use crate::utility::GeneralSum;
use std::cell::Cell;

#[derive(Default)]
struct Calls {
    resets: Cell<usize>,
    steps: Cell<usize>,
    clones: Cell<usize>,
    observation_clones: Cell<usize>,
}

struct Observation<'a>(u64, &'a Calls);

impl Clone for Observation<'_> {
    fn clone(&self) -> Self {
        let count = &self.1.observation_clones;
        count.set(count.get() + 1);
        Self(self.0, self.1)
    }
}

struct Task<'a>(&'a Calls, GeneralSum<2>);

impl Clone for Task<'_> {
    fn clone(&self) -> Self {
        self.0.clones.set(self.0.clones.get() + 1);
        Self(self.0, self.1)
    }
}

// A non-cloneable command. Different commands can produce the same observation.
#[derive(PartialEq)]
struct Command(u8);

impl<'a> Env for Task<'a> {
    type Action = Command;
    type Observation = Observation<'a>;
    type Reward = GeneralSum<2>;
    type Error = u8;

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, u8> {
        self.0.resets.set(self.0.resets.get() + 1);
        Ok(Observation(rng.next_u64(), self.0))
    }

    fn step(
        &mut self,
        action: &Command,
        rng: &mut Rng,
    ) -> Result<Step<Self::Observation, Self::Reward>, u8> {
        self.0.steps.set(self.0.steps.get() + 1);
        if action.0 == b'X' {
            return Err(action.0);
        }
        let obs = rng.next_u64();
        self.1 = GeneralSum([f64::from(action.0), (obs % 97) as f64]);
        let mut step = Step::new(Observation(obs, self.0), GeneralSum::zero());
        step.discount = if action.0 == b'?' { f64::NAN } else { 0. };
        if action.0 == b'!' {
            step.end = End::Terminated;
        }
        Ok(step)
    }

    fn step_reward_sum(&self) -> Option<Continuation<Self::Reward>> {
        Some(Continuation::new(self.1))
    }
}

#[derive(Debug, PartialEq)]
struct Script {
    actions: &'static [u8],
    draws: usize,
    resets: usize,
    trace: Vec<(u64, u64)>,
}

impl Policy<Observation<'_>> for Script {
    type Action = Command;
    type Info = ();
    type Error = &'static str;

    fn reset(&mut self) {
        self.resets += 1;
        self.trace.clear();
    }

    fn act(
        &mut self,
        obs: &Observation<'_>,
        rng: &mut Rng,
    ) -> Result<Decision<Command>, Self::Error> {
        let &key = self.actions.get(self.trace.len()).ok_or("missing action")?;
        for _ in 0..self.draws {
            rng.next_u64();
        }
        self.trace.push((obs.0, rng.next_u64()));
        Ok(Decision::new(Command(key)))
    }
}

fn scripts(paths: &[&'static [u8]]) -> Vec<Script> {
    paths
        .iter()
        .enumerate()
        .map(|(draws, &actions)| Script {
            actions,
            draws,
            resets: 0,
            trace: vec![],
        })
        .collect()
}

#[test]
fn splits_preserve_separate_streams_rewards_and_policy_order() {
    let start = EpisodeStart::sequence(57).nth(3).unwrap();
    let check = |paths: &[&'static [u8]], steps, clones| {
        let mut reference = scripts(paths);
        let expected: Vec<_> = reference
            .iter_mut()
            .map(|p| {
                start
                    .evaluate(Task(&Calls::default(), GeneralSum::zero()), p, 4)
                    .unwrap()
            })
            .collect();
        let mut players = scripts(paths);
        let calls = Calls::default();
        let result = start
            .shared(Task(&calls, GeneralSum::zero()), &mut players, 4)
            .unwrap();
        assert_eq!(result.episodes, expected);
        assert_eq!(players, reference);
        assert_eq!(
            result.logical_steps(),
            paths.iter().map(|p| p.len()).sum::<usize>()
        );
        assert_eq!(result.transitions, steps);
        assert_eq!(calls.observation_clones.get(), 0);
        assert_eq!(
            (calls.resets.get(), calls.steps.get(), calls.clones.get()),
            (1, steps, clones)
        );
    };
    // Distinct prefixes per step: 1, 4, 3, 4. The last commands agree
    // on several paths with identical observations that must stay split.
    check(&[b"0000", b"0100", b"0!", b"0100", b"010!", b"0200"], 12, 4);
    check(&[b"00!", b"00!", b"00!"], 3, 0);
    check(&[b"0000"], 4, 0);
}

#[test]
fn failures_discard_all_results_even_after_a_sibling_finishes() {
    let start = EpisodeStart::sequence(1).next().unwrap();
    let calls = Calls::default();
    let run = |paths: &[&'static [u8]], limit| {
        start.shared(Task(&calls, GeneralSum::zero()), &mut scripts(paths), limit)
    };
    assert_eq!(run(&[], 1), Err(EvalError::EmptyBudget));
    assert_eq!(run(&[b"!"], 0), Err(EvalError::EmptyBudget));
    assert_eq!(calls.resets.get(), 0);
    assert_eq!(
        run(&[b"0", b"!", b""], 1),
        Err(EvalError::Interaction(RunError::Policy("missing action")))
    );
    assert_eq!(calls.steps.get(), 0);
    assert_eq!(
        run(&[b"X", b"!", b"!"], 1),
        Err(EvalError::Interaction(RunError::Step(b'X')))
    );
    assert_eq!(calls.steps.get(), 2);
    // A fork can fail later, after the original path has run to completion.
    assert_eq!(
        run(&[b"0000", b"1?", b"1?"], 4),
        Err(EvalError::Interaction(RunError::InvalidDiscount))
    );
    assert_eq!(
        run(&[b"0000", b"1"], 4),
        Err(EvalError::Interaction(RunError::Policy("missing action")))
    );
    assert_eq!(calls.observation_clones.get(), 0);
}

#[test]
fn only_collection_and_live_crossed_suffixes_copy_observations() {
    let calls = Calls::default();
    let task = || Task(&calls, GeneralSum::zero());
    let play = |key| {
        move |obs: &Observation<'_>, _: &mut Rng| {
            Ok::<_, ()>(Decision {
                action: Command(key),
                info: obs.0,
            })
        }
    };
    let mut runner = Runner::new(task(), 9);
    let first = runner.step(&mut play(b'0')).unwrap();
    assert_eq!(runner.current().unwrap().0, first.next.observation.0);
    assert_eq!(calls.observation_clones.replace(0), 1);

    let mut callbacks = 0;
    crate::rl::evaluate_with(task(), &mut play(b'0'), 9, 2, 5, |env, episode, row| {
        callbacks += 1;
        assert_eq!((episode.steps, row.next.end), (5, End::Truncated));
        assert_eq!(row.info, row.observation.0);
        assert_eq!(env.1.of(1), (row.next.observation.0 % 97) as f64);
    })
    .unwrap();
    assert_eq!(callbacks, 2);
    let start = EpisodeStart::sequence(9).next().unwrap();
    start
        .paired(task(), &mut play(b'0'), &mut play(b'1'), 5)
        .unwrap();
    let joint = |_: &Observation<'_>, _: &mut Rng| {
        Ok::<_, ()>(Decision::new([Command(b'0'), Command(b'1')]))
    };
    start.cross(task(), joint, 1).unwrap();
    assert_eq!(calls.observation_clones.get(), 0);
    // Both first actions leave one live runner to clone for the other policy.
    start.cross(task(), joint, 5).unwrap();
    assert_eq!(calls.observation_clones.get(), 2);
}
