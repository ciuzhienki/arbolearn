//! Primitive and extended actions can share a time-major recording.

use arbolearn::{
    rl::{
        Discrete, End, Step, Transition,
        options::{Input, Options, Sequences},
        returns::{Trace, VTrace, gae, lambda_returns, off_policy_returns, vtrace},
    },
    root::Rule,
};
use arbolearn_device::{DecisionSteps, RootScores, TraceBatch, TraceSteps};
use std::num::NonZeroUsize;

const LANES: usize = 3;
type Row = Transition<usize, usize, f64, f64>;

fn value(state: usize) -> f64 {
    2. * (state + 1) as f64
}

fn path(gamma: f64) -> Vec<Row> {
    let mut programs = Sequences::default();
    programs.insert(1, [0, 0]).unwrap();
    programs.insert(2, [1, 0]).unwrap();
    let mut options = Options::new(programs, gamma, NonZeroUsize::new(4).unwrap()).unwrap();
    // The first group has a continuing option, a truncation, and a natural termination exactly at the time limit. Both finished lanes then reset.
    let inputs = [
        (0, 2, 4),
        (1, 2, 2),
        (3, 1, 1),
        (3, 0, 4),
        (0, 1, 4),
        (0, 0, 4),
        (0, 1, 4),
        (2, 2, 2),
        (1, 2, 3),
    ]
    .map(|(state, action, remaining)| {
        Input::new(Discrete::new(state, [0]), action, 0)
            .with_remaining(NonZeroUsize::new(remaining).unwrap())
    });
    let results = options
        .run_batch(inputs.clone(), |rows, out| {
            for row in rows {
                let next = row.observation.state + 1;
                out.push(Step {
                    observation: Discrete::new(next, if next == 4 { vec![] } else { vec![0] }),
                    reward: next as f64,
                    discount: 0.5,
                    end: if next == 4 {
                        End::Terminated
                    } else {
                        End::Continuing
                    },
                });
            }
            Ok::<_, ()>(())
        })
        .unwrap();
    assert_eq!(results[1].next.end, End::Truncated);
    assert_eq!(results[2].next.end, End::Terminated);
    inputs
        .into_iter()
        .zip(results)
        .zip([3, 2, 1, 1, 2, 1, 2, 2, 3])
        .map(|((input, output), duration)| {
            assert_eq!(output.info.duration.get(), duration);
            Transition {
                observation: input.observation.state,
                action: input.action,
                info: value(input.observation.state),
                next: output.next.map_observation(|obs| obs.state),
            }
        })
        .collect()
}

#[test]
fn variable_duration_traces_pay_one_outer_discount_and_keep_pre_reset_values() {
    let scores = RootScores {
        actions: 4,
        visits: [1, 2, 1, 0].repeat(4),
        eligible: [true, true, true, false].repeat(4),
        scores: (0..4)
            .map(value)
            .flat_map(|v| [v - 1., v, v + 1., f64::NAN])
            .collect(),
    };
    let rule = Rule::Visits;
    let roots = scores.readout(rule, 2).prepare().unwrap();
    assert_eq!(roots.labels().value, [2., 4., 6., 8.]);
    #[cfg(feature = "cuda")]
    let mut gpu = arbolearn_device::cuda::CudaRootBatch::from_scores(
        4,
        &scores.scores,
        Some(&scores.visits),
        Some(&scores.eligible),
        0,
    )
    .unwrap();
    let pi = |a: usize| if a == 1 { 0.5 } else { 0.25 };
    let final_value = |_: usize, &s: &usize| value(s);
    for gamma in [0., 0.5] {
        let rows = path(gamma);
        let successors: Vec<_> = rows.iter().map(|r| r.next.observation as u32).collect();
        for matched in [false, true] {
            let mu = |a| if matched { pi(a) } else { 0.5 };
            let current = DecisionSteps::from_indexed_transitions(
                &rows,
                LANES,
                |_, r| (r.observation, r.action, mu(r.action)),
                |_, &state| Some(state),
            )
            .unwrap();
            let steps = current.as_steps();
            let trace = |r: &Row| {
                Trace::retrace(
                    r.info,
                    r.info + r.action as f64 - 1.,
                    pi(r.action),
                    mu(r.action),
                )
            };
            let typed = TraceBatch::new(&rows, LANES, trace, final_value).unwrap();
            let behavior = [mu(0), f64::NAN, f64::NAN, f64::NAN, mu(2), mu(2)];
            let next = TraceSteps {
                lanes: LANES,
                rewards: steps.rewards,
                discounts: steps.discounts,
                successors: Some(&successors),
                // Terminal rows deliberately carry invalid successor slots.
                next_actions: &[0, -1, -7, -7, 2, 2],
                behavior: Some(&behavior),
            };
            #[cfg(feature = "cuda")]
            let (mut actions, mut states, mut centered) = (
                gpu.traces(next, rule).unwrap(),
                gpu.vtrace(steps, rule).unwrap(),
                gpu.advantages(steps, rule, gamma).unwrap(),
            );
            for lambda in [0., 0.5, 1.] {
                let action = typed.run_compensated(gamma, lambda).unwrap();
                let state = current.returns(&roots, gamma, lambda, 2).unwrap();
                let delta = current.advantage_returns(&roots, gamma, lambda, 2).unwrap();
                assert_eq!(
                    roots.action_returns(next, gamma, lambda, 2).unwrap(),
                    action
                );
                for lane in 0..LANES {
                    let stream = rows
                        .iter()
                        .skip(lane)
                        .step_by(LANES)
                        .copied()
                        .collect::<Vec<_>>();
                    let q = off_policy_returns(&stream, gamma, lambda, trace, final_value).unwrap();
                    let v = vtrace(
                        &stream,
                        gamma,
                        lambda,
                        |r| VTrace {
                            value: r.info,
                            target: pi(r.action),
                            behavior: mu(r.action),
                        },
                        final_value,
                    )
                    .unwrap();
                    if matched {
                        let td = lambda_returns(&stream, gamma, lambda, |&s| value(s)).unwrap();
                        assert!(v.iter().map(|r| r.target).eq(td));
                        assert_eq!(gae(&stream, gamma, lambda, |&x| x, final_value).unwrap(), v);
                    }
                    for (t, (a, b)) in q.into_iter().zip(v).enumerate() {
                        let i = t * LANES + lane;
                        assert_eq!(action[i], a);
                        assert_eq!(state[i], b.target);
                        assert_eq!(delta[i], b.advantage);
                    }
                }
                if matched && gamma == 0.5 && lambda == 1. {
                    // Independently unfold the primitive rewards with d = 1/4.
                    assert_eq!(state[..3], [1.75, 3.25, 4.]);
                    assert_eq!(state[6], 1.875);
                }
                #[cfg(feature = "cuda")]
                {
                    assert_eq!(actions.run(gamma, lambda).unwrap(), action);
                    assert_eq!(states.run(gamma, lambda).unwrap(), state);
                    assert_eq!(centered.run(1., lambda).unwrap(), delta);
                }
            }
        }
    }
}
