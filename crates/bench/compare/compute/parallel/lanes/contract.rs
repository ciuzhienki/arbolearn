//! Small witnesses for the simulator contract.

use super::{Request, advance};
use arbolearn::{
    rl::{Discrete, Env},
    rng::Rng,
    utility::{Backup, Continuation},
};
use arbolearn_envs::CliffWalking;

fn pair() -> Discrete<usize, usize> {
    Discrete::new(36, [0, 1, 2, 3])
}

fn hidden(keys: [Option<u8>; 2]) -> ([u8; 2], Vec<u8>, usize) {
    let s = pair();
    let requests = [0, 1].map(|lane| Request {
        lane,
        observation: &s,
        action: &1,
    });
    let mut worlds = [3, 7];
    let mut out = Vec::new();
    let mut cost = 0;
    advance(
        &requests,
        &mut worlds,
        &mut out,
        &mut Vec::new(),
        |_, r| keys[r.lane],
        |w, _| {
            cost += 1;
            *w += 1;
            Ok::<_, ()>(*w)
        },
    )
    .unwrap();
    (worlds, out, cost)
}

#[test]
fn equal_observations_cannot_certify_hidden_state() {
    let direct = hidden([None, None]);
    assert_eq!(direct, ([4, 8], vec![4, 8], 2));
    assert_eq!(hidden([Some(3), Some(7)]), direct);
    assert_eq!(hidden([Some(3), None]), direct);
    assert_eq!(hidden([Some(0), Some(0)]), ([4, 4], vec![4, 4], 1));
}

#[test]
fn an_initial_seed_does_not_describe_a_shifted_stream() {
    let run = |complete| {
        let mut env = CliffWalking::slippery();
        let mut rng = Rng::new(45);
        let s = env.reset(&mut rng).unwrap();
        let requests = [0, 1].map(|lane| Request {
            lane,
            observation: &s,
            action: &1,
        });
        let mut worlds = [(env.clone(), rng.clone()), (env, rng)];
        for _ in 0..4 {
            worlds[1].1.next_u64();
        }
        let mut out = Vec::new();
        advance(
            &requests,
            &mut worlds,
            &mut out,
            &mut Vec::new(),
            |(_, rng), _| Some(if complete { rng.state() } else { [45; 4] }),
            |(env, rng), r| env.step(r.action, rng),
        )
        .unwrap();
        out.iter()
            .map(|s| (s.observation.state, s.reward))
            .collect::<Vec<_>>()
    };
    assert_eq!(run(true), [(36, -100.), (24, -1.)]);
    assert_eq!(run(false), [(36, -100.), (36, -100.)]);
}

#[test]
fn distinct_actions_and_uncertified_draws_always_run() {
    let s = pair();
    let actions = [1, 2, 1, 1, 1];
    let requests = actions
        .iter()
        .enumerate()
        .map(|(lane, action)| Request {
            lane,
            observation: &s,
            action,
        })
        .collect::<Vec<_>>();
    let mut worlds = [0; 5];
    let mut calls = Vec::new();
    let mut out = Vec::new();
    let mut groups = Vec::new();
    for t in 1..=2 {
        out.clear();
        advance(
            &requests,
            &mut worlds,
            &mut out,
            &mut groups,
            |_, r| (r.lane < 3).then_some(0),
            |w, r| {
                calls.push(r.lane);
                *w += *r.action;
                Ok::<_, ()>(*w)
            },
        )
        .unwrap();
        assert_eq!(worlds, [t, t * 2, t, t, t]);
        assert_eq!(out, worlds);
    }
    assert_eq!(calls, [0, 1, 3, 4, 0, 1, 3, 4]);
}

#[test]
fn a_single_request_bypasses_certification_and_propagates_failure() {
    let s = pair();
    let requests = [Request {
        lane: 1,
        observation: &s,
        action: &2,
    }];
    let mut out = Vec::<u8>::new();
    let result = advance(
        &requests,
        &mut [0, 1],
        &mut out,
        &mut Vec::<(usize, u8)>::new(),
        |_, _| panic!("single request"),
        |w, _| Err(*w),
    );
    assert_eq!(result, Err(1));
    assert!(out.is_empty());
}

#[test]
fn replacing_a_continuation_by_its_rounded_value_loses_a_unit() {
    use arbolearn::rl::{
        Step,
        options::{Input, Options, Sequences},
    };
    use std::num::NonZeroUsize;

    let run = |share: bool, round: bool| {
        let m = 2f64.powi(54);
        let mut programs = Sequences::default();
        programs.insert(4, [1, 0]).unwrap();
        programs.insert(5, [2, 0]).unwrap();
        let mut options = Options::new(programs, 1., NonZeroUsize::new(3).unwrap()).unwrap();
        let inputs = [4, 5].map(|id| Input::new(pair(), id, 0));
        let mut worlds = [0, 0];
        let mut groups = Vec::new();
        let mut calls = 0;
        let result = options
            .run_batch_scored(inputs, |requests, out| {
                advance(
                    requests,
                    &mut worlds,
                    out,
                    &mut groups,
                    |tick, _| share.then_some(*tick),
                    |tick, _| {
                        calls += 1;
                        *tick += 1;
                        let score = if *tick == 1 {
                            Continuation::new(-m)
                        } else {
                            Continuation::new(1.).prepend(Backup {
                                reward: m,
                                discount: 1.,
                            })
                        };
                        let raw = if round {
                            Continuation::new(score.value())
                        } else {
                            score
                        };
                        Ok::<_, ()>((Step::new(pair(), 1.), raw))
                    },
                )
            })
            .unwrap();
        (
            result
                .into_iter()
                .map(|(_, raw)| raw.value())
                .collect::<Vec<_>>(),
            calls,
        )
    };
    assert_eq!(run(false, false), (vec![1., 1.], 4));
    assert_eq!(run(true, false), (vec![1., 1.], 3));
    assert_eq!(run(true, true), (vec![0., 0.], 3));
}
