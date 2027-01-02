//! Explicit priors and repeated counterfactual root decisions.

use super::*;
use arbolearn::root::{Branch, PriorUpdate, PriorValue, Selection, TreePolicy, prior_targets};
use arbolearn::utility::{ActionEstimate, GeneralSum};

#[test]
fn prior_updates_match_sparse_branches_with_heterogeneous_actors() -> Result<(), Error> {
    let model = table(false);
    let single = model.to_f32()?;
    let roots = (0..73).map(|i| Root::new(i % 2)).collect::<Vec<_>>();
    let actors = (0..roots.len()).map(|i| (i % 2) as u32).collect::<Vec<_>>();
    let requests = (0..roots.len())
        .map(|i| match i % 4 {
            0 => None,
            1 => Some(0),
            _ => Some(1),
        })
        .collect::<Vec<_>>();
    let priors = (0..roots.len())
        .flat_map(|i| {
            if i % 2 == 0 {
                [f64::NAN, 7., f64::INFINITY, -1.]
            } else {
                [0., 2., 1., 3.]
            }
        })
        .collect::<Vec<_>>();
    for max_depth in [None, Some(1)] {
        let cfg = Config {
            max_depth,
            ..config()
        };
        for mut forest in [
            model.search_forest(&roots, cfg, 3)?,
            single.search_forest(&roots, cfg, 2)?,
        ] {
            let original = forest.shared_columns();
            for interior in [
                TreePolicy::PREDICTED.interior.with_trace_decay(0.5),
                PriorUpdate::new(100.).with_max_kl(0.12).into(),
                PriorUpdate::reverse_kl(1.2)
                    .with_value(PriorValue::Transfer)
                    .into(),
                PriorUpdate::new(1.).with_value(PriorValue::Transfer).into(),
                Rule::Visits.into(),
            ] {
                let q = [0, 1].map(|p| forest.revalue(p, interior).unwrap());
                for update in [
                    PriorUpdate::new(0.),
                    PriorUpdate::new(0.7),
                    PriorUpdate::new(120.).with_max_kl(0.04),
                    PriorUpdate::reverse_kl(0.7).with_value(PriorValue::Soft),
                    PriorUpdate::reverse_kl(120.)
                        .with_max_kl(0.04)
                        .with_value(PriorValue::Transfer),
                    PriorUpdate::new(0.7).with_value(PriorValue::Soft),
                    PriorUpdate::new(100.)
                        .with_max_kl(0.05)
                        .with_value(PriorValue::Transfer),
                ] {
                    let got = forest.prior_targets(interior, &priors, update, 3)?;
                    let snapshot = forest.prior_decisions(interior, &priors, update, 3)?;
                    assert_eq!(snapshot.labels(), &got);
                    let estimates = forest.prior_estimates::<GeneralSum<2>>(
                        interior, &priors, update, &requests, 2,
                    )?;
                    for (i, (&actor, &request)) in actors.iter().zip(&requests).enumerate() {
                        let value =
                            |a: usize| GeneralSum(q.each_ref().map(|v| v.scores[4 * i + a]));
                        let active = (0..4).filter(|&a| original.visits[4 * i + a] > 0);
                        let p = active
                            .clone()
                            .map(|a| priors[4 * i + a])
                            .collect::<Vec<_>>();
                        let want = prior_targets(
                            actor as u8,
                            active.map(|a| Branch::new(a, value(a))),
                            &p,
                            update,
                        )
                        .unwrap();
                        let mut weights = [0.; 4];
                        for (a, w) in want.policy {
                            weights[a] = w;
                        }
                        let v = want.value.unwrap();
                        assert_eq!(&got.policy[4 * i..4 * i + 4], weights);
                        assert_eq!(&got.value[2 * i..2 * i + 2], v.0);
                        let expected = match request {
                            None => ActionEstimate::bootstrap(v),
                            Some(a) => ActionEstimate {
                                value: v,
                                q: value(a),
                                probability: Selection::Sample
                                    .probability(weights.into_iter(), a)
                                    .unwrap(),
                            },
                        };
                        assert_eq!(estimates[i], expected);
                    }
                    if max_depth == Some(1) {
                        let direct = original.prior_targets(&actors, &priors, update, 1)?;
                        assert_eq!(got.policy, direct.policy);
                        assert_eq!(got.value, direct.value);
                    }
                }
            }
            assert_eq!(forest.columns(), &*original);
        }
    }
    Ok(())
}

#[test]
fn zero_weight_above_the_supported_maximum_never_affects_a_reverse_update() -> Result<(), Error> {
    let model = Table::new(&[
        State {
            player: 0,
            chance: false,
            value: vec![0.],
            actions: [0., -1., 0.5]
                .map(|r| {
                    Some(Edge {
                        child: 1,
                        prior: 1.,
                        reward: vec![r],
                        discount: 1.,
                    })
                })
                .to_vec(),
        },
        State {
            player: 0,
            chance: false,
            value: vec![0.],
            actions: vec![None; 3],
        },
    ])?;
    let roots = [Root::new(0)];
    let cfg = Config {
        budget: 3,
        max_depth: Some(1),
        ..config()
    };
    let mut host = model.search_forest(&roots, cfg, 1)?;
    #[cfg(feature = "cuda")]
    let mut device = model.cuda(0).search_forest(&roots, cfg)?;
    let weights = [1., 1., 0.];
    let update = PriorUpdate::reverse_kl(1.);
    let best = 0.5_f64.sqrt();
    for rule in [update, update.with_max_kl(0.03)] {
        let check = host.prior_targets(Rule::Visits, &weights, rule, 1)?;
        let expected = host.columns().prior_targets(&[0], &weights, rule, 1)?;
        if rule == update {
            close(&expected.policy, &[best, 1. - best, 0.]);
        }
        close(&check.policy, &expected.policy);
        close(&check.value, &expected.value);
        #[cfg(feature = "cuda")]
        {
            let actual = device.prior_targets(Rule::Visits, &weights, rule)?;
            close(&actual.policy, &expected.policy);
            close(&actual.value, &expected.value);
        }
    }
    Ok(())
}

#[test]
fn rejected_prior_or_query_does_not_consume_the_forest() -> Result<(), Error> {
    let mut f = table(false).search_forest(&[Root::new(0), Root::new(1)], config(), 1)?;
    let run = |f: &mut arbolearn_device::Forest, p: &[f64]| f.prior_targets(Rule::Visits, p, 1., 1);
    let mut p = [1.; 8];
    assert_eq!(run(&mut f, &p[..7]).err(), Some(Error::Dimensions));
    p[4..].fill(0.);
    assert_eq!(run(&mut f, &p).err(), Some(Error::Root { row: 1 }));
    p[7] = 1.;
    assert_eq!(
        f.prior_estimates::<GeneralSum<2>>(Rule::Visits, &p, 1., &[Some(0), None], 1)
            .err(),
        Some(Error::Root { row: 0 })
    );
    let ok = run(&mut f, &p)?;
    assert_eq!(ok.policy, [0., 1., 0., 0., 0., 0., 0., 1.]);
    Ok(())
}

#[test]
fn a_representable_prior_tail_survives_the_projection() -> Result<(), Error> {
    let roots = [Root::new(1), Root::new(1)];
    let model = table(false);
    for max_depth in [None, Some(1)] {
        let cfg = Config {
            max_depth,
            ..config()
        };
        let mut host = model.search_forest(&roots, cfg, 1)?;
        #[cfg(feature = "cuda")]
        let mut gpu = model.cuda(0).search_forest(&roots, cfg)?;
        // The actor scores 4 and 7 on the first two actions. The second row supports only a tie at 7.
        for (beta, [a, b], tail) in [
            (250., [1e35, 1e-35], 1.9016849634750063e-256),
            (225., [1e-35; 2], 7.09945017032607e-294),
            (745. / 3., [0.5; 2], f64::from_bits(1)),
            (250., [1e-35, 1e35], 0.),
        ] {
            let weights = [a, b, 0., 0., 0., 1., 3., 0.];
            let reverse = PriorUpdate::reverse_kl(beta);
            for update in [
                PriorUpdate::new(beta),
                PriorUpdate::new(beta).with_value(PriorValue::Soft),
                reverse,
            ] {
                let reference = host.columns().prior_targets(&[1; 2], &weights, update, 1)?;
                let check = |policy: &[f64]| {
                    let want = if update == reverse {
                        reference.policy[0]
                    } else {
                        tail
                    };
                    if want == 0. {
                        assert_eq!(policy[0], 0.);
                    } else {
                        assert!(
                            (policy[0] / want - 1.).abs() < 1e-14,
                            "{update:?} {policy:?}"
                        );
                    }
                    assert_eq!(&policy[4..], [0., 0.25, 0.75, 0.]);
                };
                let result = host.prior_targets(Rule::Visits, &weights, update, 1)?;
                check(&result.policy);
                assert_eq!(result.policy, reference.policy);
                #[cfg(feature = "cuda")]
                check(&gpu.prior_targets(Rule::Visits, &weights, update)?.policy);
            }
        }
    }
    Ok(())
}

#[test]
fn extreme_prior_weights_and_invalid_rows_can_be_replayed() -> Result<(), Error> {
    let roots = [Root::new(1), Root::new(1), Root::new(1)];
    let model = table(false);
    let raw = [
        [f64::MAX, 1., f64::from_bits(1), f64::MAX],
        [f64::from_bits(1), f64::from_bits(2), 0., 0.],
        [8., 1., 0., 4.],
    ];
    for max_depth in [None, Some(1)] {
        let cfg = Config {
            max_depth,
            ..config()
        };
        let mut f = model.search_forest(&roots, cfg, 1)?;
        #[cfg(feature = "cuda")]
        let mut gpu = model.cuda(0).search_forest(&roots, cfg)?;
        let raw = raw.as_flattened();
        for (bad, want) in [
            (-1., Error::Config),
            (f64::NAN, Error::Config),
            (f64::INFINITY, Error::Config),
            (0., Error::Root { row: 1 }),
        ] {
            let mut p = raw.to_vec();
            p[4..8].fill(bad);
            assert_eq!(
                f.prior_targets(Rule::Visits, &p, 1., 2).err(),
                Some(want.clone())
            );
            #[cfg(feature = "cuda")]
            assert_eq!(gpu.prior_targets(Rule::Visits, &p, 1.).err(), Some(want));
        }
        for update in [
            PriorUpdate::new(0.7),
            PriorUpdate::new(42.).with_max_kl(0.),
            PriorUpdate::reverse_kl(0.),
            PriorUpdate::reverse_kl(42.).with_max_kl(0.),
            PriorUpdate::reverse_kl(0.7),
            PriorUpdate::reverse_kl(f64::MAX).with_max_kl(0.1),
            PriorUpdate::reverse_kl(1.).with_value(PriorValue::Transfer),
            PriorUpdate::reverse_kl(f64::MAX).with_value(PriorValue::Soft),
            PriorUpdate::new(f64::MAX).with_max_kl(0.1),
            PriorUpdate::new(1.).with_max_kl(1e-12),
            PriorUpdate::new(1.).with_value(PriorValue::Transfer),
            PriorUpdate::new(1e-40).with_value(PriorValue::Soft),
            PriorUpdate::new(f64::MAX)
                .with_max_kl(1e-10)
                .with_value(PriorValue::Soft),
        ] {
            let got = f.prior_targets(Rule::Visits, raw, update, 2)?;
            let reference = f.columns().prior_targets(&[1; 3], raw, update, 1)?;
            assert_eq!(got.policy, reference.policy, "{update:?}");
            assert_eq!(got.value, reference.value, "{update:?}");
            #[cfg(feature = "cuda")]
            {
                let labels = gpu.prior_decisions(Rule::Visits, raw, update)?;
                assert_eq!(labels.shape(), (3, 4, 2));
                let read = labels.read()?;
                close(read.policy.as_ref(), &got.policy);
                close(read.value.as_ref(), &got.value);
            }
        }
    }
    Ok(())
}

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-9, "{a:?} vs {b:?}");
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_prior_query_includes_zero_mass_actions_and_partial_warps() -> Result<(), Error> {
    let model = table(false);
    let compact = model.to_f32()?;
    let roots = (0..73).map(|i| Root::new(i % 2)).collect::<Vec<_>>();
    let selections = (0..roots.len())
        .map(|i| match i % 4 {
            0 => None,
            1 => Some(0),
            _ => Some(1),
        })
        .collect::<Vec<_>>();
    let priors = (0..roots.len())
        .flat_map(|i| {
            if i % 2 == 0 {
                [f64::NAN, 7., f64::INFINITY, -1.]
            } else {
                [0., 2., 1., 3.]
            }
        })
        .collect::<Vec<_>>();
    let interior = TreePolicy::PREDICTED.interior.with_trace_decay(0.5);
    for max_depth in [None, Some(1)] {
        let cfg = Config {
            max_depth,
            ..config()
        };
        let mut host = model.search_forest(&roots, cfg, 3)?;
        for mut dev in [
            model.cuda(0).search_forest(&roots, cfg)?,
            compact.cuda(0).search_forest(&roots, cfg)?,
        ] {
            let report = dev.columns()?;
            assert_eq!(
                dev.prior_targets(interior, &priors[1..], 1.).err(),
                Some(Error::Dimensions)
            );
            let mut missing = selections.clone();
            missing[0] = Some(0);
            assert_eq!(
                dev.prior_estimates::<GeneralSum<2>>(interior, &priors, 1., &missing)
                    .err(),
                Some(Error::Root { row: 0 })
            );
            for update in [
                PriorUpdate::new(0.),
                PriorUpdate::new(0.7),
                PriorUpdate::new(120.).with_max_kl(0.04),
                PriorUpdate::reverse_kl(0.7).with_value(PriorValue::Soft),
                PriorUpdate::reverse_kl(120.)
                    .with_max_kl(0.04)
                    .with_value(PriorValue::Transfer),
                PriorUpdate::new(0.7).with_value(PriorValue::Soft),
                PriorUpdate::new(100.)
                    .with_max_kl(0.05)
                    .with_value(PriorValue::Transfer),
            ] {
                let full = host.prior_targets(interior, &priors, update, 2)?;
                let got = dev.prior_targets(interior, &priors, update)?;
                close(&got.policy, &full.policy);
                close(&got.value, &full.value);
                let expected = host.prior_estimates::<GeneralSum<2>>(
                    interior,
                    &priors,
                    update,
                    &selections,
                    2,
                )?;
                let queries =
                    dev.prior_estimates::<GeneralSum<2>>(interior, &priors, update, &selections)?;
                assert_eq!(expected.len(), queries.len());
                for (x, y) in queries.iter().zip(expected) {
                    close(&x.value.0, &y.value.0);
                    close(&x.q.0, &y.q.0);
                    close(&[x.probability], &[y.probability]);
                }
            }
            assert_eq!(dev.columns()?, report);
        }
    }
    Ok(())
}

#[path = "prior/planner.rs"]
mod planner;

#[test]
fn repeated_interior_updates_start_from_the_actor_prior() -> Result<(), Error> {
    use arbolearn::root::TreeRule;
    let model = table(false);
    let compact = model.to_f32()?;
    let roots = vec![Root::new(0); 73];
    let actions = vec![Some(1); roots.len()];
    let priors = [0., 2., 0., 0.].repeat(roots.len());
    for mut host in [
        model.search_forest(&roots, config(), 3)?,
        compact.search_forest(&roots, config(), 2)?,
    ] {
        let report = host.columns().clone();
        #[cfg(feature = "cuda")]
        let mut devices = [
            model.cuda(0).search_forest(&roots, config())?,
            compact.cuda(0).search_forest(&roots, config())?,
        ];
        assert_eq!(
            host.targets(PriorUpdate::new(-1.), Rule::Visits).err(),
            Some(Error::Config)
        );
        for (update, decay) in [
            (PriorUpdate::new(0.), 1.),
            (PriorUpdate::new(0.75), 1.),
            (PriorUpdate::reverse_kl(0.75), 1.),
            (
                PriorUpdate::reverse_kl(0.75).with_value(PriorValue::Soft),
                1.,
            ),
            (
                PriorUpdate::reverse_kl(80.)
                    .with_max_kl(0.03)
                    .with_value(PriorValue::Transfer),
                0.25,
            ),
            (PriorUpdate::new(80.).with_max_kl(0.03), 0.25),
            (PriorUpdate::new(1.).with_max_kl(0.), 1.),
            (PriorUpdate::new(0.75).with_value(PriorValue::Soft), 1.),
            (
                PriorUpdate::new(80.)
                    .with_max_kl(0.03)
                    .with_value(PriorValue::Transfer),
                0.25,
            ),
            (PriorUpdate::new(0.), 1.),
        ] {
            let rule = TreeRule::from(update).with_trace_decay(decay);
            let branches = RETURNS
                .into_iter()
                .enumerate()
                .map(|(a, v)| Branch::new(a, GeneralSum(v)));
            let next = prior_targets(1, branches, &[1., 3., 1., 3.], update)
                .unwrap()
                .value
                .unwrap()
                .0;
            let want =
                [0, 1].map(|p| REWARD[p] + 0.5 * (INITIAL[p] * (1. - decay) + next[p] * decay));
            // A different read must not overwrite priors on the retained nodes.
            host.targets(Rule::GREEDY, Rule::Visits)?;
            let actual = host.targets_parallel(rule, Rule::Argmax, 3)?;
            close(&actual.value, &want.repeat(roots.len()));
            let q = host.prior_estimates::<GeneralSum<2>>(rule, &priors, update, &actions, 2)?;
            for v in &q {
                close(&v.value.0, &want);
                assert_eq!(v.q, v.value);
                assert_eq!(v.probability, 1.);
            }
            #[cfg(feature = "cuda")]
            for dev in &mut devices {
                dev.targets(Rule::GREEDY, Rule::Visits)?;
                close(&dev.targets(rule, Rule::Argmax)?.value, &actual.value);
                for v in dev.prior_estimates::<GeneralSum<2>>(rule, &priors, update, &actions)? {
                    close(&v.value.0, &want);
                    assert_eq!(v.q, v.value);
                    assert_eq!(v.probability, 1.);
                }
                let ys = dev.revalue(0, rule)?.values(Rule::Visits)?;
                close(&ys, &vec![want[0]; roots.len()]);
            }
        }
        assert_eq!(host.columns(), &report);
    }
    Ok(())
}

#[path = "prior/charged.rs"]
mod charged;

#[cfg(feature = "cuda")]
#[path = "prior/profile.rs"]
mod profile;

#[path = "prior/wide.rs"]
mod wide;
