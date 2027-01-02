use super::*;

#[test]
fn zero_lambda_rounds_the_same_target_with_or_without_advantages() {
    use crate::rl::{
        Replay,
        returns::{ReturnFit, gae, lambda_returns},
    };
    use crate::utility::GeneralSum;

    // In the first case the target and in the second the advantage lie
    // just below the midpoint between 1 and its predecessor. Scaling
    // the inputs by 2^1024 puts that midpoint at overflow.
    let scale = |x: f64| GeneralSum([x, (2. * x) * 2f64.powi(1023)]);
    let below = GeneralSum([1f64.next_down(), f64::MAX]);
    let mut fit = ReturnFit::<f64>::new(NonZeroUsize::new(2).unwrap());
    let sample = fit
        .freeze()
        .edges([(Backup::identity(), 0.), (Backup::identity(), 2.)])
        .unwrap();
    fit.observe(sample, 1.).unwrap();
    let plan = fit.freeze();
    assert_eq!(plan.weights().collect::<Vec<_>>(), [(1, 0.5), (2, 0.5)]);
    for (r, d, v, b, target) in [
        (
            0.5600000000000012,
            1. - 25. * 2f64.powi(-53),
            0.44,
            0.,
            below,
        ),
        (
            0.5,
            0.5,
            0.4999999999999999,
            -0.24999999999999997,
            scale(0.75),
        ),
    ] {
        let rows = [Transition {
            observation: 0,
            action: 0,
            info: (),
            next: Step {
                observation: 1,
                reward: scale(r),
                discount: d,
                end: End::Truncated,
            },
        }];
        let mut teacher = |queries: &[ActionQuery<'_, i32, i32>]| {
            Ok::<Vec<_>, ()>(
                queries
                    .iter()
                    .map(|q| {
                        ActionEstimate::bootstrap(scale(if *q.observation == 1 { v } else { b }))
                    })
                    .collect(),
            )
        };
        let one = NonZeroUsize::MIN;
        let mut replay = Replay::new(one);
        replay.push(rows[0]);
        let window = replay.sequence(0, 0, one).unwrap();
        let expected = [Advantage {
            target,
            advantage: below,
        }];
        for lambda in [0., 1.] {
            let cfg = TraceConfig {
                lambda,
                ..Default::default()
            };
            let targets = reanalyze_returns(&rows, &mut teacher, cfg, |_| panic!()).unwrap();
            let labels = reanalyze_advantages(&rows, &mut teacher, cfg, |_| panic!()).unwrap();
            let sampled = reanalyze_starts(&[&window], &mut teacher, cfg, |_| None).unwrap();
            assert_eq!(targets, [target]);
            assert_eq!(labels, expected);
            assert_eq!(sampled, targets);
            assert_eq!(
                lambda_returns(&rows, 1., lambda, |_| scale(v)).unwrap(),
                targets
            );
            assert_eq!(
                off_policy_returns(&rows, 1., lambda, |_| panic!(), |_, _| scale(v)).unwrap(),
                targets
            );
            assert_eq!(
                gae(&rows, 1., lambda, |_| scale(b), |_, _| scale(v)).unwrap(),
                expected
            );
        }
        let plain = plan.forecast(&rows, 1., |_| scale(v)).unwrap();
        let refreshed = plan
            .reanalyze_forecasts(&rows, &mut teacher, 1., 0, None, |_| panic!())
            .unwrap();
        assert_eq!(plan.targets(&rows, 1., |_| scale(v)).unwrap(), [target]);
        for sample in [&plain, &refreshed[0]] {
            assert_eq!(sample.target(), target);
            assert!(sample.estimates().all(|(_, value)| value == target));
        }
    }
}

#[test]
fn a_small_advantage_survives_a_rounded_cut_and_a_live_predecessor() {
    let m = 2f64.powi(54);
    let rows = [(-m, End::Continuing), (1., End::Truncated)]
        .into_iter()
        .enumerate()
        .map(|(i, (reward, end))| Transition {
            observation: i,
            action: 0,
            info: (),
            next: Step {
                observation: i + 1,
                reward,
                discount: 1.,
                end,
            },
        })
        .collect::<Vec<_>>();
    let mut teacher = |queries: &[ActionQuery<'_, usize, i32>]| {
        Ok::<Vec<_>, ()>(
            queries
                .iter()
                .map(|q| ActionEstimate {
                    value: if *q.observation == 0 { 0. } else { m },
                    q: m,
                    probability: 1.,
                })
                .collect(),
        )
    };
    for lambda in [0., 0.5, 1.] {
        let cfg = TraceConfig {
            lambda,
            ..Default::default()
        };
        let labels = reanalyze_advantages(&rows, &mut teacher, cfg, |_| None).unwrap();
        assert_eq!(labels[1].target, m);
        assert_eq!(labels[1].advantage, 1.);
        assert_eq!(labels[0].target, lambda);
        assert_eq!(labels[0].advantage, lambda);
    }
}

#[test]
fn a_finite_cutoff_near_max_survives_all_one_step_paths() {
    use crate::rl::{Replay, returns::ReturnFit};

    // Rounding 0.75 * v before adding r gives infinity. The full sum
    // rounds to MAX, even when the value comes from a time limit.
    let v = (3. * 2f64.powi(51) + 1.) * 2f64.powi(971);
    let r = (7. * 2f64.powi(50) - 3.) * 2f64.powi(970);
    let rows = [Transition {
        observation: 0,
        action: 0,
        info: (),
        next: Step {
            observation: 1,
            reward: r,
            discount: 0.75,
            end: End::Truncated,
        },
    }];
    let mut teacher = |batch: &[ActionQuery<'_, i32, i32>]| {
        Ok::<Vec<_>, ()>(
            batch
                .iter()
                .map(|q| ActionEstimate::bootstrap(if *q.observation == 1 { v } else { 0. }))
                .collect(),
        )
    };
    let one = NonZeroUsize::MIN;
    let plan = ReturnFit::<f64>::new(one).freeze();
    let expected = [f64::MAX];
    assert_eq!(plan.targets(&rows, 1., |_| v).unwrap(), expected);
    assert_eq!(
        plan.reanalyze(&rows, &mut teacher, 1., 0, None, |_| None)
            .unwrap(),
        expected
    );
    let mut replay = Replay::new(one);
    replay.push(rows[0]);
    let window = replay.sequence(0, 0, one).unwrap();
    for lambda in [0., 1.] {
        let cfg = TraceConfig {
            lambda,
            ..Default::default()
        };
        let labels = reanalyze_returns(&rows, &mut teacher, cfg, |_| None).unwrap();
        let sampled = reanalyze_starts(&[&window], &mut teacher, cfg, |_| None).unwrap();
        let shifted = reanalyze_advantages(&rows, &mut teacher, cfg, |_| None).unwrap();
        assert_eq!(labels, expected);
        assert_eq!(sampled, expected);
        assert_eq!(shifted[0].target, f64::MAX);
    }
    let mut overflowing = rows[0].next;
    overflowing.reward = f64::MAX;
    assert_eq!(
        bootstrap_returns(&[overflowing], &mut teacher, 1., 0, None),
        Err(TraceError::Return(Error::NonFinite))
    );
}
