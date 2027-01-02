use super::*;
mod readout;
use arbolearn::rl::{ActionEvaluator, ActionQuery};

#[test]
fn collection_and_target_snapshots_use_the_same_legal_sweep_as_tables() {
    let device = device();
    let mut learner = Dqn::new(
        Scores::new(&device, [500., 1., 3.]),
        &device,
        DqnConfig::default(),
    )
    .unwrap();
    learner.target = Scores::new(&device, [50., 7., 1.]);
    let obs = row().observation;
    for rule in [
        RootRule::Visits,
        RootRule::Boltzmann(1.2),
        RootRule::Elite(1),
        RootRule::EpsilonGreedy(0.2),
    ] {
        for (mut policy, scores) in [
            (learner.policy(rule), [3., 1.]),
            (learner.target_policy(rule), [1., 7.]),
        ] {
            let mut rng = Rng::new(22);
            let decision = policy.act(&obs, &mut rng).unwrap();
            let estimate = policy
                .evaluate_actions(&[ActionQuery {
                    observation: &obs,
                    action: Some(&decision.action),
                    seed: 0,
                }])
                .unwrap()[0];
            let slot = obs
                .actions
                .iter()
                .position(|&a| a == decision.action)
                .unwrap();
            assert_eq!(estimate, rule.action_estimate(&scores, slot).unwrap());
            assert_eq!(estimate.probability, decision.info.probability);
        }
    }
    let mut invalid = learner.policy(RootRule::Elite(3));
    assert!(matches!(
        invalid.act(&obs, &mut Rng::new(0)),
        Err(Error::Control(DataError::InvalidRule))
    ));
}

#[cfg(feature = "search")]
#[test]
fn frozen_q_policies_supply_the_prior_and_critic_inside_a_model_search() {
    use arbolearn::rl::{
        control::ValuePolicy,
        planning::{Deterministic, OneStep, ScoreUse, Scored},
    };
    use arbolearn_device::{Config, ModelPlanner};
    use std::num::NonZeroUsize;

    let device = device();
    let mut learner = Dqn::new(
        Scores::new(&device, [500., 1., 3.]),
        &device,
        DqnConfig::default(),
    )
    .unwrap();
    learner.target = Scores::new(&device, [50., 7., 1.]);
    let root = row().observation;
    for (policy, expected, first) in [
        (learner.policy(RootRule::Visits), 3.8, 2),
        (learner.target_policy(RootRule::Visits), 7.4, 1),
    ] {
        let step =
            |_: &Vec<f32>, _: usize| Ok::<_, ()>(Step::new(Discrete::new(vec![2.0], [1, 2]), 1.));
        let model = Deterministic::new(0.5, step, |_| -100.).unwrap();
        // The scorer uses the legal order at each depth. Slot zero carries the largest score and is masked at both decisions.
        let mut teacher = Scored::new(
            model,
            ValuePolicy::new(policy, RootRule::EpsilonGreedy(0.2)),
            ScoreUse::Both,
        );
        let rows = OneStep::new(&mut teacher).values(&[&root]).unwrap();
        assert_eq!(rows[0].values.len(), 2);
        assert!(
            rows[0]
                .values
                .iter()
                .all(|(_, q)| (q - expected).abs() < 1e-6)
        );

        let mut planner = ModelPlanner::new(
            teacher,
            NonZeroUsize::new(3).unwrap(),
            Config {
                budget: 1,
                max_depth: Some(1),
                ..Default::default()
            },
        );
        let mut rng = Rng::new(16);
        let decision = planner.act(&root, &mut rng).unwrap();
        assert_eq!(decision.info.visits[first], 1);
        assert!((decision.info.qvalues[first][0] - expected).abs() < 1e-6);
        planner.config.budget = 2;
        let both = planner.act(&root, &mut rng).unwrap().info;
        assert_eq!(both.visits, [0, 1, 1]);
        assert!((both.policy_value[0] - expected).abs() < 1e-6);
    }
}

#[test]
fn the_online_sweep_prices_every_recorded_move_with_the_frozen_target() {
    use arbolearn::rl::ActionEstimate;
    let device = device();
    let mut learner = Dqn::new(
        Scores::new(&device, [500., 1., 3.]),
        &device,
        DqnConfig {
            gamma: 0.5,
            ..Default::default()
        },
    )
    .unwrap();
    learner.target = Scores::new(&device, [50., 7., 1.]);
    let data = row();
    let obs = &data.next.observation;
    let mut pair = learner.double_policy(RootRule::GREEDY);
    let row = pair.targets(&[obs]).unwrap().pop().unwrap();
    assert_eq!(row.policy, [(2, 1.), (1, 0.)]);
    assert_eq!(row.value, Some(1.));
    let step = data.next.backup(0.5).apply(row.value.unwrap());
    assert_eq!(step as f32, learner.targets(&[&data]).unwrap()[0]);
    let queries = [Some(&2), Some(&1), None].map(|action| ActionQuery {
        seed: 0,
        observation: obs,
        action,
    });
    assert_eq!(
        pair.evaluate_actions(&queries).unwrap(),
        [
            ActionEstimate {
                q: 1.,
                probability: 1.,
                value: 1.
            },
            ActionEstimate {
                q: 7.,
                probability: 0.,
                value: 1.
            },
            ActionEstimate::bootstrap(1.)
        ]
    );
    learner.target = Scores::new(&device, [999., -2., -4.]);
    assert_eq!(pair.targets(&[obs]).unwrap(), [row]);
    assert_eq!(
        learner
            .double_policy(RootRule::GREEDY)
            .targets(&[obs])
            .unwrap()[0]
            .value,
        Some(-4.)
    );
}

#[cfg(feature = "search")]
#[test]
fn double_dqn_leaves_keep_the_online_prior_when_the_target_disagrees() {
    use arbolearn::model::Prediction;
    use arbolearn::rl::planning::{Deterministic, Model, OneStep, ScoreUse, Scored};
    let device = device();
    let mut learner = Dqn::new(
        Scores::new(&device, [500., 1., 3.]),
        &device,
        DqnConfig::default(),
    )
    .unwrap();
    learner.target = Scores::new(&device, [50., 7., 1.]);
    let root = row().observation;
    let step =
        |_: &Vec<f32>, _: usize| Ok::<_, ()>(Step::new(Discrete::new(vec![2.0], [1, 2]), 1.));
    let model = Deterministic::new(0.5, step, |_| -100.).unwrap();
    let pair = learner.double_policy(RootRule::EpsilonGreedy(0.5));
    let mut teacher = Scored::new(model, pair, ScoreUse::Both);
    let mut roots = vec![];
    teacher.initial(&[&root], &mut roots);
    let Prediction::Decision {
        actions,
        priors,
        value,
        ..
    } = &roots[0]
    else {
        panic!()
    };
    assert_eq!(actions, &[2, 1]);
    assert!((priors[0] / priors[1] - 3.).abs() < 1e-6);
    assert_eq!(*value, 2.5);
    let rows = OneStep::new(&mut teacher).values(&[&root]).unwrap();
    assert_eq!(rows[0].values, [(2, 3.5), (1, 3.5)]);
}

#[test]
fn ordered_heads_match_depth_one_roots_across_warp_boundaries() -> Result<(), Error> {
    use super::super::_batch::Support;
    use arbolearn::root::masked_argmax;
    use burn::tensor::{Int, TensorData};
    let dev = device();
    for width in [1usize, 3, 31, 32, 33, 67, 257] {
        let n = 7;
        let mut order = vec![i32::MAX; n * width];
        let mut values = vec![f32::NAN; n * width];
        let mut scores = vec![f32::INFINITY; n * width];
        let mut expected = Vec::new();
        for row in 0..n {
            // Reverse slot order. A different critic distinguishes ties within one lane, between lanes, and across multiple passes.
            let mut q = Vec::new();
            let mut y = Vec::new();
            for j in (0..width).rev() {
                if j + 1 != width && (j + row) % 5 == 1 {
                    continue;
                }
                let pos = row * width + j;
                order[pos] = q.len() as i32;
                scores[pos] = match row {
                    0 => 0.,
                    1 => -f32::MAX,
                    2 => {
                        if j % 2 == 0 {
                            0.
                        } else {
                            -0.
                        }
                    }
                    _ => ((j * 11 + row * 7) % 17) as f32 - 8.,
                };
                values[pos] = ((j * 7 + row) % 43) as f32 - 21.;
                q.push(f64::from(scores[pos]));
                y.push(f64::from(values[pos]));
            }
            expected.push([
                masked_argmax(&y, None, None).unwrap().1 as f32,
                masked_argmax(&q, Some(&y), None).unwrap().1 as f32,
            ]);
        }
        let make = |v| Tensor::<2>::from_data(TensorData::new(v, [n, width]), &dev);
        let critic = make(values);
        let q = make(scores);
        let ranks = Tensor::<2, Int>::from_data(TensorData::new(order, [n, width]), &dev);
        for double in [false, true] {
            let selector = double.then_some(q.clone());
            #[cfg(feature = "cpu-fast")]
            assert!(
                super::super::_root::flex_maximum(&critic, selector.as_ref(), &ranks, None)
                    .is_some()
            );
            #[cfg(feature = "cube-root")]
            assert_eq!(
                crate::_cube::root::first_maximum(&critic, selector.as_ref(), &ranks, None)
                    .is_some(),
                crate::_cube::eager_cuda(&dev)
            );
            let result = super::super::_root::expected(
                RootRule::Argmax,
                &Support::Order(ranks.clone()),
                critic.clone(),
                || Ok(selector),
                None,
            )?;
            let actual = read(result)?;
            if double {
                use super::super::_root::{Selection, expected as evaluate};
                let unused = Tensor::<2>::from_data(
                    TensorData::new(vec![f32::NAN; 3 * width], [3, width]),
                    &dev,
                );
                let all = Tensor::cat(vec![unused, q.clone()], 0);
                assert!(Selection::suffix(all.clone(), n + 3).is_err());
                assert!(matches!(
                    evaluate(
                        RootRule::Argmax,
                        &Support::Order(ranks.clone()),
                        critic.clone(),
                        || Selection::suffix(all.clone(), 1),
                        None,
                    ),
                    Err(Error::Dimensions)
                ));
                // Keep the row order but force a strided selector view.
                let all = all.transpose().into_data();
                let all = Tensor::<2>::from_data(all, &dev).transpose();
                #[cfg(feature = "cube-root")]
                assert_eq!(
                    crate::_cube::root::first_maximum_at(&critic, Some(&all), &ranks, None, 3)
                        .is_some(),
                    crate::_cube::eager_cuda(&dev)
                );
                let value = evaluate(
                    RootRule::Argmax,
                    &Support::Order(ranks.clone()),
                    critic.clone(),
                    || Selection::suffix(all, 3),
                    None,
                )?;
                assert_eq!(read(value)?, actual);
            }
            assert_eq!(
                actual,
                expected
                    .iter()
                    .map(|y| y[usize::from(double)])
                    .collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

#[test]
fn ordered_roots_reject_nonfinite_unselected_legal_logits_on_strided_views() -> Result<(), Error> {
    use super::super::_batch::Support;
    use burn::tensor::{Int, TensorData};
    let dev = device();
    for width in [3, 31, 32, 33, 257] {
        let n = 7;
        let mut order = vec![i32::MAX; n * width];
        let mut y = vec![f32::NAN; n * width];
        let mut x = vec![f32::INFINITY; n * width];
        for i in 0..n {
            // Put an illegal NaN between two legal values. Last slot wins in both heads. Rows 1..=3 have bad payoffs, 4..=6 bad selectors.
            let last = (width - 1) * n + i;
            order[last] = 0;
            order[i] = 1;
            x[last] = 2.;
            y[last] = -0.;
            let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
            y[i] = if (1..=3).contains(&i) {
                bad[i - 1]
            } else {
                -1.
            };
            x[i] = if i > 3 { bad[i - 4] } else { 1. };
        }
        let make =
            |data| Tensor::<2>::from_data(TensorData::new(data, [width, n]), &dev).transpose();
        let ranks =
            Tensor::<2, Int>::from_data(TensorData::new(order, [width, n]), &dev).transpose();
        let critic = make(y);
        let selector = make(x);
        for double in [false, true] {
            let output = super::super::_root::expected(
                RootRule::Argmax,
                &Support::Order(ranks.clone()),
                critic.clone(),
                || Ok(double.then(|| selector.clone())),
                None,
            )?
            .try_into_data()
            .map_err(|_| Error::Output)?;
            let actual = output.as_slice::<f32>().map_err(|_| Error::Output)?;
            assert_eq!(actual.len(), n);
            for (i, &value) in actual.iter().enumerate() {
                if i == 0 || (!double && i > 3) {
                    assert_eq!(value, 0.);
                    if double {
                        assert!(value.is_sign_negative());
                    }
                } else {
                    assert!(value.is_nan(), "width={width}, row={i}, value={value}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn ordered_backups_ignore_closed_aliases_and_retain_open_failures() -> Result<(), Error> {
    use super::super::_batch::Support;
    use crate::_backup::Edges;
    use burn::tensor::Int;
    let d = device();
    // A closed transition may point at an invalid live root. It has no successor and must never inherit the error or the sign of its zero.
    let critic = Tensor::<2>::from_data(
        [[f32::NAN, 2., 3.], [7., 12., 13.], [4., -7., f32::INFINITY]],
        &d,
    );
    let scores = Tensor::<2>::from_data([[1., 3., 4.], [4., 4., 1.], [0., 2., f32::NAN]], &d);
    let ranks = Tensor::<2, Int>::from_data([[0, 1, 2], [1, 0, 2], [0, 1, i32::MAX]], &d);
    let r = Tensor::<2>::from_data([[0.], [-0.], [1.], [2.], [1.], [3.]], &d);
    let dsc = Tensor::<2>::from_data([[0.5], [0.], [0.25], [0.], [1.], [0.5]], &d);
    let ids = Tensor::<2, Int>::from_data([[0], [0], [1], [0], [2], [1]], &d);
    let edges = Edges {
        reward: &r,
        discount: &dsc,
        restore: Some(&ids),
    };
    let support = Support::Order(ranks.clone());
    for double in [false, true] {
        let pick = || Ok(double.then(|| scores.clone()));
        #[cfg(feature = "cpu-fast")]
        assert!(
            super::super::_root::flex_maximum(
                &critic,
                double.then_some(&scores),
                &ranks,
                Some(edges)
            )
            .is_some()
        );
        #[cfg(feature = "cube-root")]
        assert_eq!(
            crate::_cube::root::first_maximum(
                &critic,
                double.then_some(&scores),
                &ranks,
                Some(edges)
            )
            .is_some(),
            crate::_cube::eager_cuda(&d)
        );
        let reduce = |link| {
            super::super::_root::expected(RootRule::Argmax, &support, critic.clone(), pick, link)
        };
        let direct = reduce(Some(edges))?;
        let separate = edges.apply(reduce(None)?);
        let (v1, v2) = if double { (12., -7.) } else { (13., 4.) };
        for actual in [direct, separate] {
            let data = actual.try_into_data().map_err(|_| Error::Output)?;
            let [bad, zero, first, end, last, repeated] =
                data.as_slice::<f32>().map_err(|_| Error::Output)?
            else {
                return Err(Error::Output);
            };
            assert!(bad.is_nan());
            assert_eq!(zero.to_bits(), (-0f32).to_bits());
            assert_eq!(
                [*first, *end, *last, *repeated],
                [1. + 0.25 * v1, 2., 1. + v2, 3. + 0.5 * v1]
            );
        }
    }
    Ok(())
}

#[cfg(any(feature = "cpu-fast", feature = "cube-root"))]
#[test]
fn invalid_compact_indices_are_ignored_only_when_closed() -> Result<(), Error> {
    use crate::_backup::Edges;
    use burn::tensor::Int;
    let d = device();
    let critic = Tensor::<2>::from_data([[7.]], &d);
    let ranks = Tensor::<2, Int>::from_data([[0]], &d);
    let rewards = Tensor::<2>::from_data([[1.], [-0.], [2.], [3.], [4.]], &d);
    let discount = Tensor::<2>::from_data([[1.], [0.], [0.], [1.], [1.]], &d);
    let ids = Tensor::<2, Int>::from_data([[0], [-1], [1], [-1], [1]], &d);
    let edges = Edges {
        reward: &rewards,
        discount: &discount,
        restore: Some(&ids),
    };
    #[cfg(feature = "cpu-fast")]
    let result = super::super::_root::flex_maximum(&critic, None, &ranks, Some(edges));
    #[cfg(all(feature = "cube-root", not(feature = "cpu-fast")))]
    let result = {
        if !crate::_cube::eager_cuda(&d) {
            return Ok(());
        }
        crate::_cube::root::first_maximum(&critic, None, &ranks, Some(edges))
    };
    use super::super::{
        _batch::Support,
        _root::{Selection, expected},
    };
    let combined = Tensor::<2>::from_data([[f32::NAN], [1.]], &d);
    let suffix = expected(
        RootRule::Argmax,
        &Support::Order(ranks),
        critic,
        || Selection::suffix(combined, 1),
        Some(edges),
    )?;
    for obtained in [result.ok_or(Error::Output)?, suffix] {
        let result = obtained.try_into_data().map_err(|_| Error::Output)?;
        let [live, zero, closed, negative, large] =
            result.as_slice::<f32>().map_err(|_| Error::Output)?
        else {
            return Err(Error::Output);
        };
        assert_eq!(
            (*live, zero.to_bits(), *closed),
            (8., (-0f32).to_bits(), 2.)
        );
        assert!(negative.is_nan() && large.is_nan());
    }
    Ok(())
}
