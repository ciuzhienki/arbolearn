//! Decisions share a likelihood across players, including when the next actor changes.

use super::*;
use arbolearn_device::{DecisionBatch, VTraceSteps, VectorTargets};

#[cfg(feature = "cuda")]
#[path = "trajectories/resident.rs"]
mod resident;

fn records() -> VTraceSteps<'static> {
    VTraceSteps {
        bootstrap_roots: None,
        lanes: 2,
        roots: Some(&[1, 0, 0, 1, 1, 0]),
        actions: &[0, 0, 1, 1, 0, 1],
        behavior: &[0.5, 0.25, 0.75, 1., 0.5, 0.25],
        discounts: &[1., 0.5, 1., 0., 0.5, 1.],
        rewards: &[2., 3., 6., -1., 8., 9., 5., -7., -5., 8., 1., -2.],
        cuts: Some(&[false, true, false, false, false, false]),
        bootstrap: Some(&[
            f64::NAN,
            f64::NAN,
            3.,
            4.,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            10.,
            -1.,
            8.,
            12.,
        ]),
    }
}

// Independent reverse recursion using the measured policy, without the trace packing code.
fn reference(
    labels: &VectorTargets,
    steps: VTraceSteps<'_>,
    gamma: f64,
    lambda: f64,
) -> (Vec<f64>, Vec<f64>) {
    let rows = steps.actions.len();
    let root = |row: usize| steps.roots.map_or(row, |ids| ids[row] as usize);
    let mut values = vec![0.; steps.rewards.len()];
    let mut relative = values.clone();
    for row in (0..rows).rev() {
        let pi = labels.policy[root(row) * labels.actions + steps.actions[row] as usize];
        let rho = (pi / steps.behavior[row]).min(1.);
        let d = gamma * steps.discounts[row];
        let next = row + steps.lanes;
        for p in 0..labels.players {
            let i = row * labels.players + p;
            let v = labels.value[root(row) * labels.players + p];
            let continuation = if d == 0. || rho == 0. {
                0.
            } else if next >= rows || steps.cuts.is_some_and(|c| c[row]) {
                steps.bootstrap.unwrap()[i]
            } else {
                labels.value[root(next) * labels.players + p]
                    + lambda * relative[next * labels.players + p]
            };
            relative[i] = rho * (steps.rewards[i] - v + d * continuation);
            values[i] = v + relative[i];
        }
    }
    (values, relative)
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&x, &y)) in actual.iter().zip(expected).enumerate() {
        assert!((x - y).abs() < 1e-12, "at {i} got {x} expected {y}");
    }
}

#[test]
fn shared_likelihoods_with_changing_actors_cuts_and_nonterminal_last_steps() {
    let model = model();
    let roots = [0, 1].map(|s| {
        let mut root = arbolearn_device::Root::new(s);
        root.exclude = vec![2];
        root
    });
    for max_depth in [Some(1), None] {
        let config = Config {
            budget: 12,
            max_depth,
            ..Default::default()
        };
        let mut forest = model.search_forest(&roots, config, 2).unwrap();
        for rule in [Rule::EpsilonGreedy(0.5), Rule::GREEDY] {
            let labels = forest.targets(Rule::Visits, rule).unwrap();
            let frozen = forest.decisions_parallel(Rule::Visits, rule, 2).unwrap();
            assert_eq!(frozen.shape(), (2, 3, 2));
            assert_eq!(frozen.labels(), &labels);
            let steps = records();
            let batch = frozen.vtrace(steps, 4).unwrap();
            assert_eq!(batch.shape(), (3, 4));
            #[cfg(feature = "cuda")]
            let (snapshot, mut states) = {
                let mut trees = model.cuda(0).search_forest(&roots, config).unwrap();
                let stored = trees.decisions(Rule::Visits, rule).unwrap();
                assert_eq!(stored.shape(), (2, 3, 2));
                assert!(trees.decisions(Rule::Visits, Rule::Elite(3)).is_err());
                trees.targets(Rule::Visits, Rule::Boltzmann(2.)).unwrap();
                drop(trees);
                let returned = stored.read().unwrap();
                close(returned.value.as_slice(), &labels.value);
                close(returned.policy.as_slice(), &labels.policy);
                let states = stored.vtrace(steps).unwrap();
                (stored, states)
            };
            for (gamma, lambda) in [(0., 0.), (0.95, 0.), (0.75, 0.6), (1., 1.)] {
                let (absolute, relative) = reference(&labels, steps, gamma, lambda);
                let edges = frozen.advantages(steps, gamma, 3).unwrap();
                close(&frozen.returns(steps, gamma, lambda, 4).unwrap(), &absolute);
                close(
                    &frozen.advantage_returns(steps, gamma, lambda, 4).unwrap(),
                    &relative,
                );
                close(&batch.run(gamma, lambda).unwrap(), &absolute);
                close(&batch.run_compensated(gamma, lambda).unwrap(), &absolute);
                close(&edges.run(1., lambda).unwrap(), &relative);
                close(&edges.run_compensated(1., lambda).unwrap(), &relative);
                #[cfg(feature = "cuda")]
                {
                    let mut adv = snapshot.advantages(steps, gamma).unwrap();
                    close(&states.run(gamma, lambda).unwrap(), &absolute);
                    close(&states.run_compensated(gamma, lambda).unwrap(), &absolute);
                    close(&adv.run(1., lambda).unwrap(), &relative);
                    close(&adv.run_compensated(1., lambda).unwrap(), &relative);
                }
            }
            let bad = VTraceSteps {
                actions: &[0, 0, 1, 3, 1, 0],
                ..steps
            };
            assert!(matches!(
                labels.vtrace(bad, 1),
                Err(Error::Transition { row: 3 })
            ));
            #[cfg(feature = "cuda")]
            {
                assert!(matches!(
                    snapshot.vtrace(bad),
                    Err(Error::Transition { row: 3 })
                ));
                assert!(matches!(
                    snapshot.advantages(bad, 0.75),
                    Err(Error::Transition { row: 3 })
                ));
                assert!(snapshot.advantages(steps, f64::NAN).is_err());
                close(
                    &snapshot.vtrace(steps).unwrap().run(0.7, 1.).unwrap(),
                    &batch.run(0.7, 1.).unwrap(),
                );
            }
        }
    }
}

#[test]
fn malformed_labels_and_missing_bootstrap_use_physical_indices() {
    let mut labels = VectorTargets {
        actions: 2,
        players: 2,
        policy: vec![1., 0., 0., 1.],
        value: vec![2., 3., 1., -1.],
    };
    let steps = records();
    assert!(matches!(labels.vtrace(steps, 0), Err(Error::Config)));
    assert!(matches!(
        labels.vtrace(
            VTraceSteps {
                rewards: &[0.; 6],
                ..steps
            },
            1
        ),
        Err(Error::Dimensions)
    ));
    assert!(matches!(
        labels.vtrace(
            VTraceSteps {
                bootstrap: Some(&[0.; 6]),
                ..steps
            },
            1
        ),
        Err(Error::Dimensions)
    ));
    let cut = VTraceSteps {
        bootstrap: None,
        ..steps
    };
    assert!(matches!(
        labels.vtrace(cut, 1),
        Err(Error::Transition { row: 1 })
    ));
    assert!(labels.advantages(cut, 0., 1).is_ok());
    let mut corrupt = steps.rewards.to_vec();
    corrupt[9] = f64::NAN;
    assert!(matches!(
        labels.vtrace(
            VTraceSteps {
                rewards: &corrupt,
                ..steps
            },
            2
        ),
        Err(Error::Transition { row: 4 })
    ));
    labels.policy[2] = 0.25;
    assert!(matches!(
        DecisionBatch::try_from(labels.clone()),
        Err(Error::Root { row: 1 })
    ));
    assert!(matches!(
        labels.vtrace(steps, 1),
        Err(Error::Root { row: 1 })
    ));
    labels.policy[2] = 0.;
    labels.value[3] = f64::NAN;
    assert!(matches!(
        labels.advantages(steps, 1., 1),
        Err(Error::Numerical { row: 1 })
    ));
    labels.value.pop();
    assert!(matches!(labels.vtrace(steps, 1), Err(Error::Dimensions)));
}

#[test]
fn contiguous_time_order_keeps_three_player_groups_across_worker_boundaries() {
    let n = 33_003;
    let labels = VectorTargets {
        actions: 1,
        players: 3,
        policy: vec![1.; n],
        value: (0..3 * n).map(|i| (i % 11) as f64 - 5.).collect(),
    };
    let mut discounts = vec![0.5; n];
    discounts[n - 3..].fill(0.);
    let steps = VTraceSteps {
        bootstrap_roots: None,
        lanes: 3,
        rewards: &labels.value,
        discounts: &discounts,
        actions: &vec![0; n],
        roots: None,
        cuts: None,
        bootstrap: None,
        behavior: &vec![1.; n],
    };
    let (v, a) = reference(&labels, steps, 0.9, 0.8);
    let saved = labels.decisions().unwrap();
    close(&saved.returns(steps, 0.9, 0.8, 4).unwrap(), &v);
    close(&saved.advantage_returns(steps, 0.9, 0.8, 4).unwrap(), &a);
    for workers in [1, 4] {
        close(
            &labels
                .vtrace(steps, workers)
                .unwrap()
                .run(0.9, 0.8)
                .unwrap(),
            &v,
        );
        close(
            &labels
                .advantages(steps, 0.9, workers)
                .unwrap()
                .run(1., 0.8)
                .unwrap(),
            &a,
        );
    }
}

#[test]
fn validated_decisions_can_borrow_or_own_the_original_columns() {
    let labels = VectorTargets {
        actions: 2,
        players: 2,
        policy: vec![1., 0., 0.25, 0.75],
        value: vec![2., 3., 1., -1.],
    };
    let p = labels.policy.as_ptr();
    let v = labels.value.as_ptr();
    let borrowed = labels.decisions().unwrap();
    assert_eq!(borrowed.labels().policy.as_ptr(), p);
    assert_eq!(borrowed.labels().value.as_ptr(), v);
    let path = borrowed.vtrace(records(), 1).unwrap();
    assert!(matches!(borrowed.vtrace(records(), 0), Err(Error::Config)));
    assert!(matches!(
        borrowed.advantages(records(), f64::NAN, 1),
        Err(Error::Config)
    ));
    assert!(matches!(
        borrowed.vtrace(
            VTraceSteps {
                lanes: 0,
                ..records()
            },
            1
        ),
        Err(Error::Dimensions)
    ));
    let owned = DecisionBatch::try_from(labels).unwrap();
    assert_eq!(owned.shape(), (2, 2, 2));
    let repeated = owned.vtrace(records(), 2).unwrap();
    let mut released = owned.into_labels();
    assert_eq!(released.policy.as_ptr(), p);
    assert_eq!(released.value.as_ptr(), v);
    released.policy.fill(f64::NAN);
    released.value.fill(f64::NAN);
    assert_eq!(path.run(0.9, 0.7).unwrap(), repeated.run(0.9, 0.7).unwrap());
}

#[test]
fn optional_columns_and_invalid_indices_at_warp_boundaries() {
    const N: usize = 69;
    let roots = (0..N)
        .map(|i| {
            let mut root = arbolearn_device::Root::new(i % 2);
            root.exclude = vec![2];
            root
        })
        .collect::<Vec<_>>();
    let cfg = Config {
        budget: 12,
        max_depth: Some(1),
        ..Default::default()
    };
    let model = model();
    let rule = Rule::EpsilonGreedy(0.5);
    let batch = model
        .search_forest(&roots, cfg, 2)
        .unwrap()
        .decisions(Rule::Visits, rule)
        .unwrap();
    #[cfg(feature = "cuda")]
    let gpu = model
        .cuda(0)
        .search_forest(&roots, cfg)
        .unwrap()
        .decisions(Rule::Visits, rule)
        .unwrap();
    let indices = std::array::from_fn::<_, N, _>(|i| ((3 * i + 1) % N) as u32);
    let actions = std::array::from_fn::<_, N, _>(|i| (i % 2) as u32);
    let cuts = std::array::from_fn::<_, N, _>(|i| i % 9 == 0);
    let rewards = std::array::from_fn::<_, { N * 2 }, _>(|i| (i % 7) as f64 - 3.);
    for bits in 0..8 {
        let bootstrap = (bits & 4 != 0).then_some(&[1.5; N * 2][..]);
        let cuts = (bits & 2 != 0).then_some(&cuts[..]);
        let discounts = std::array::from_fn::<_, N, _>(|i| {
            if bootstrap.is_none() && (i + 3 >= N || cuts.is_some_and(|c| c[i])) {
                0.
            } else {
                0.75
            }
        });
        let steps = VTraceSteps {
            bootstrap_roots: None,
            lanes: 3,
            roots: (bits & 1 != 0).then_some(&indices),
            actions: &actions,
            rewards: &rewards,
            discounts: &discounts,
            cuts,
            bootstrap,
            behavior: &[0.5; N],
        };
        let (v, a) = reference(batch.labels(), steps, 0.9, 0.7);
        close(&batch.returns(steps, 0.9, 0.7, 4).unwrap(), &v);
        close(&batch.advantage_returns(steps, 0.9, 0.7, 4).unwrap(), &a);
        close(&batch.vtrace(steps, 4).unwrap().run(0.9, 0.7).unwrap(), &v);
        close(
            &batch
                .advantages(steps, 0.9, 4)
                .unwrap()
                .run(1., 0.7)
                .unwrap(),
            &a,
        );
        #[cfg(feature = "cuda")]
        {
            close(&gpu.vtrace(steps).unwrap().run(0.9, 0.7).unwrap(), &v);
            close(
                &gpu.advantages(steps, 0.9).unwrap().run(1., 0.7).unwrap(),
                &a,
            );
        }
    }

    let mut ids = indices;
    ids[32] = u32::MAX;
    let mut slots = actions;
    slots[33] = u32::MAX;
    let mut mu = [0.5; N];
    mu[31] = f64::NAN;
    let mut corrupt = rewards;
    corrupt[2 * 16 + 1] = f64::INFINITY;
    let path = VTraceSteps {
        bootstrap_roots: None,
        lanes: 3,
        roots: Some(&indices),
        actions: &slots,
        rewards: &rewards,
        discounts: &[1.; N],
        cuts: None,
        bootstrap: Some(&rewards),
        behavior: &[0.5; N],
    };
    let bad_id = VTraceSteps {
        roots: Some(&ids),
        ..path
    };
    let bad_prob = VTraceSteps {
        behavior: &mu,
        ..bad_id
    };
    let bad_payoff = VTraceSteps {
        rewards: &corrupt,
        ..bad_prob
    };
    for (s, row) in [(path, 33), (bad_id, 32), (bad_prob, 31), (bad_payoff, 16)] {
        let error = Some(Error::Transition { row });
        assert_eq!(batch.returns(s, 0.8, 0.7, 4).err(), error);
        assert_eq!(batch.advantage_returns(s, 0.8, 0.7, 4).err(), error);
        assert_eq!(batch.vtrace(s, 4).err(), error);
        assert_eq!(batch.advantages(s, 0.8, 4).err(), error);
        #[cfg(feature = "cuda")]
        {
            assert_eq!(gpu.vtrace(s).err(), error);
            assert_eq!(gpu.advantages(s, 0.8).err(), error);
        }
    }
}

#[test]
fn single_pass_preserves_rounded_discounts_live_bootstraps_and_scaled_differences() {
    let small = f64::from_bits(1);
    let run = |p: f64, v: f64, r: f64, d: f64, gamma: f64, last: Option<f64>| {
        let labels = VectorTargets {
            actions: 2,
            players: 1,
            policy: vec![p, 1. - p],
            value: vec![v],
        };
        let frozen = labels.decisions().unwrap();
        let steps = VTraceSteps {
            bootstrap_roots: None,
            lanes: 1,
            rewards: &[r],
            discounts: &[d],
            actions: &[0],
            behavior: &[1.],
            roots: None,
            cuts: None,
            bootstrap: last.as_ref().map(std::slice::from_ref),
        };
        let state = frozen.returns(steps, gamma, 1., 4);
        let advantage = frozen.advantage_returns(steps, gamma, 1., 4);
        assert_eq!(
            state,
            frozen.vtrace(steps, 1).and_then(|b| b.run(gamma, 1.))
        );
        assert_eq!(
            advantage,
            frozen
                .advantages(steps, gamma, 1)
                .and_then(|b| b.run(1., 1.))
        );
        (state, advantage)
    };
    let (v, a) = run(small, 0., 0., 0.6, 0.6, Some(1e308));
    assert_eq!(v.unwrap(), [small * 1e308]);
    assert_eq!(a.unwrap(), [small * 1e308]);
    let (v, a) = run(0.25, -f64::MAX, f64::MAX, 0., 1., None);
    assert!(v.unwrap()[0].is_finite());
    assert_eq!(a.unwrap(), [0.5 * f64::MAX]);
    let (v, a) = run(1., 1e16, 1., 1., 1., Some(1e16));
    assert_eq!(v.unwrap(), [1e16]);
    assert_eq!(a.unwrap(), [1.]);
    let (v, a) = run(0., 5., 3., 1., 1., Some(f64::NAN));
    assert_eq!(v.unwrap(), [5.]);
    assert_eq!(a.unwrap(), [0.]);
    let (v, a) = run(1., 5., 3., 1., 0., None);
    assert_eq!(v, Err(Error::Transition { row: 0 }));
    assert_eq!(a.unwrap(), [-2.]);
    let (v, a) = run(1., 0., 0., 1., 1., None);
    assert_eq!(v, Err(Error::Transition { row: 0 }));
    assert_eq!(a, Err(Error::Transition { row: 0 }));
}
