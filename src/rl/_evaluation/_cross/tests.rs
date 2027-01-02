use super::*;
use crate::rl::{RunError, Step};
use std::cell::Cell;

#[derive(Clone)]
struct Task<'a> {
    calls: &'a Cell<usize>,
    elapsed: usize,
}

impl Env for Task<'_> {
    type Observation = (usize, u64);
    type Action = i32;
    type Reward = f64;
    type Error = ();

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, ()> {
        self.elapsed = 0;
        Ok((0, rng.next_u64()))
    }

    fn step(&mut self, &action: &i32, rng: &mut Rng) -> Result<Step<Self::Observation>, ()> {
        self.calls.set(self.calls.get() + 1);
        self.elapsed += 1;
        let obs = (self.elapsed, rng.next_u64());
        let reward = f64::from(action) + (obs.1 % 997) as f64;
        match action {
            -1 => Ok(Step::terminal(obs, reward)),
            -2 => Err(()),
            -3 => Ok(Step::terminal(obs, f64::INFINITY)),
            _ => Ok(Step::new(obs, reward)),
        }
    }
}

fn start() -> EpisodeStart {
    EpisodeStart(Rng::new(712))
}

#[test]
fn each_leaf_matches_a_replay_from_the_start_with_state_and_randomness() {
    let calls = Cell::new(0);
    let task = Task {
        calls: &calls,
        elapsed: 0,
    };
    // The captured counter depends on which branch owns the policy.
    let mut memory = 0;
    let pair = move |&(t, obs): &(usize, u64), rng: &mut Rng| {
        assert_eq!(t, memory);
        memory += 1;
        let x = ((obs ^ rng.next_u64()) % 1000) as i32;
        Ok::<_, ()>(Decision {
            action: [x, if t < 2 { x } else { x + 1 }],
            info: t,
        })
    };
    let result = start().cross(task.clone(), pair, 7).unwrap();
    assert_eq!(result.common_steps, 2);
    assert_eq!(result.fork.unwrap().1.info, 2);
    assert_eq!(calls.get(), 2 + 2 + 4 * 4);
    for (first, paths) in result.paths.into_iter().enumerate() {
        for (later, path) in paths.into_iter().enumerate() {
            let mut replay = pair;
            let expected = start()
                .evaluate(
                    task.clone(),
                    &mut |obs: &(usize, u64), rng: &mut Rng| {
                        let actions = replay(obs, rng)?.action;
                        Ok::<_, ()>(Decision::new(
                            actions[if obs.0 <= 2 { first } else { later }],
                        ))
                    },
                    7,
                )
                .unwrap();
            assert_eq!(path.episode, expected);
            assert_eq!(path.changes, first + 4 * later);
        }
    }
}

#[test]
fn agreements_share_one_path_and_a_terminal_split_has_no_continuation() {
    let calls = Cell::new(0);
    let run = |limit, pair| {
        start().cross(
            Task {
                calls: &calls,
                elapsed: 0,
            },
            move |_: &(usize, u64), _: &mut Rng| Ok::<_, ()>(Decision::new(pair)),
            limit,
        )
    };
    let same = run(3, [7, 7]).unwrap();
    assert!(same.fork.is_none());
    assert_eq!(same.common_steps, 3);
    assert_eq!(calls.get(), 3);
    assert_eq!(same.paths, [[same.paths[0][0]; 2]; 2]);
    let paths = run(1, [-1, 5]).unwrap().paths;
    assert_eq!(calls.get(), 5);
    assert_eq!(paths[0][0], paths[0][1]);
    assert_eq!(paths[1][0], paths[1][1]);
    assert_eq!(paths[0][0].episode.end, End::Terminated);
    assert_eq!(paths[1][0].episode.end, End::Truncated);
    let paths = run(3, [-1, 5]).unwrap().paths;
    assert_eq!(paths[0][1].episode.steps, 1);
    assert_eq!(paths[1][0].episode.steps, 2);
    assert_eq!(paths[1][1].episode.steps, 3);
    assert_eq!(paths[1][1].changes, 3);
}

#[test]
fn one_failed_branch_invalidates_the_whole_comparison() {
    let calls = Cell::new(0);
    let run = |limit, second| {
        start().cross(
            Task {
                calls: &calls,
                elapsed: 0,
            },
            move |_: &(usize, u64), _: &mut Rng| Ok::<_, ()>(Decision::new([0, second])),
            limit,
        )
    };
    assert!(matches!(run(0, 0), Err(EvalError::EmptyBudget)));
    assert!(matches!(
        run(1, -2),
        Err(EvalError::Interaction(RunError::Step(())))
    ));
    assert!(matches!(run(1, -3), Err(EvalError::NonFiniteReward)));
    let failed = start().cross(
        Task {
            calls: &calls,
            elapsed: 0,
        },
        |&(step, _): &(usize, u64), _: &mut Rng| {
            if step == 0 {
                Ok(Decision::new([0, 1]))
            } else {
                Err(17)
            }
        },
        2,
    );
    assert!(matches!(
        failed,
        Err(EvalError::Interaction(RunError::Policy(17)))
    ));
}

#[test]
fn a_simulator_can_distinguish_signed_zero_before_and_after_the_split() {
    #[derive(Clone)]
    struct Sign;
    impl Env for Sign {
        type Observation = ();
        type Action = f64;
        type Reward = f64;
        type Error = ();
        fn reset(&mut self, _: &mut Rng) -> Result<(), ()> {
            Ok(())
        }
        fn step(&mut self, x: &f64, _: &mut Rng) -> Result<Step<()>, ()> {
            Ok(Step::new((), if x.is_sign_negative() { 1. } else { 0. }))
        }
    }
    let pair = |_: &(), _: &mut Rng| Ok::<_, ()>(Decision::new([0., -0.]));
    let test = start()
        .cross_by(Sign, pair, 4, |a, b| a.to_bits() == b.to_bits())
        .unwrap();
    assert_eq!(test.common_steps, 0);
    assert_eq!(
        test.paths.map(|row| row.map(|path| path.episode.reward)),
        [[0., 3.], [1., 4.]]
    );
    assert_eq!(
        test.paths.map(|row| row.map(|path| path.changes)),
        [[0, 3], [1, 4]]
    );
}

#[test]
fn inspect_exactly_the_common_prefix_only_if_there_is_a_fork() {
    for split in [0, 2, 4] {
        let calls = Cell::new(0);
        let task = Task {
            calls: &calls,
            elapsed: 0,
        };
        let mut seen = None;
        let outcome = start().inspect_fork(
            task,
            |&(step, _): &(usize, u64), _: &mut Rng| {
                Ok::<_, ()>(Decision::new([0, i32::from(step == split)]))
            },
            4,
            PartialEq::eq,
            |env| seen = Some((env.elapsed, env.calls.get())),
        );
        assert!(outcome.is_ok());
        assert_eq!(seen, (split < 4).then_some((split, split)));
    }
}
