//! Updating a policy must invalidate even short, already cached lists of candidates.

use super::*;
use crate::{Config, Root, RootPolicy, Rule, TableColumns};

const WIDTH: usize = 32;

fn example(value: &[f64], pair: [f64; 2]) -> Table {
    let mut legal = [false; 3 * WIDTH];
    let mut priors = [f64::NAN; 3 * WIDTH];
    let mut child = [u32::MAX; 3 * WIDTH];
    for (slot, weight, to) in [
        (0, pair[0], 1),
        (27, pair[1], 2),
        (WIDTH, 3., 0),
        (WIDTH + 1, 1., 2),
        (WIDTH + 26, 0., 1),
    ] {
        legal[slot] = true;
        priors[slot] = weight;
        child[slot] = to;
    }
    Table::from_columns(TableColumns {
        player: &[1, 0, 1],
        chance: Some(&[false, true, false]),
        value,
        legal: &legal,
        priors: &priors,
        child: &child,
        reward: &[0.25; 3 * WIDTH * 2],
        discount: &[0.75; 3 * WIDTH],
    })
    .unwrap()
}

const VALUES: [f64; 6] = [1., 2., 3., -4., -5., 6.];
fn head(pair: [f64; 2]) -> [f64; 3 * WIDTH] {
    let mut raw = [f64::NAN; 3 * WIDTH];
    raw[0] = pair[0];
    raw[27] = pair[1];
    raw
}

#[test]
fn rebuilding_and_replacing_actions_give_the_same_visits_including_zeros_and_exclusions() {
    let original = example(&[0.; 6], [3., 1.]);
    let roots = [0, 0, 1, 2].map(Root::new);
    let seed = Config {
        budget: 1,
        ..Config::default()
    };
    let before = original.search_forest(&roots, seed, 1).unwrap();
    assert_eq!(before.columns().visits[0], 1);
    let tiny = f64::from_bits(1);
    for pair in [
        [1., 3.],
        [0., 1.],
        [0., 0.],
        [tiny, tiny * 3.],
        [f64::MAX, f64::MAX],
    ] {
        let mut policy = head(pair);
        let updated = original.with_predictions(&VALUES, &policy).unwrap();
        policy.fill(0.);
        let direct = example(&VALUES, pair);
        assert_eq!(updated.weights, direct.weights);
        assert!(Arc::ptr_eq(&original.index, &updated.index));
        assert!(Arc::ptr_eq(&original.data, &updated.data));
        assert!(!Arc::ptr_eq(&original.weights, &updated.weights));
        let mut excluded = roots.clone();
        excluded[0].exclude = vec![27];
        excluded[2].exclude = vec![1];
        for cfg in [
            seed,
            Config { budget: 0, ..seed },
            Config {
                budget: 12,
                gumbel_scale: 0.5,
                ..seed
            },
            Config {
                budget: 48,
                rule: Rule::Puct { c: 1., fpu: 0. },
                root: Some(RootPolicy::Interior),
                ..seed
            },
        ] {
            for inputs in [&roots, &excluded] {
                let after = updated.search_columns(inputs, cfg, 2).unwrap();
                assert_eq!(after, direct.search_columns(inputs, cfg, 1).unwrap());
            }
        }
    }
    assert_eq!(
        original.search_columns(&roots, seed, 1).unwrap(),
        *before.columns()
    );
}

#[test]
fn masked_logits_share_the_network_softmax_and_legal_zero_fallback() {
    let table = example(&[9.; 6], [1., 0.]);
    for (logits, weights) in [
        ([-3., -1.], [(-2f64).exp(), 1.]),
        ([-f64::MAX, f64::MAX], [0., 1.]),
        ([f64::NEG_INFINITY, -2.], [0., 1.]),
        ([f64::NEG_INFINITY; 2], [1.; 2]),
    ] {
        let mut x = head(logits);
        x[5] = f64::INFINITY;
        let model = table.with_logits(&VALUES, &x).unwrap();
        assert_eq!(model.weights, example(&VALUES, weights).weights);
        assert_eq!(model.values(), VALUES);
    }
}

#[test]
fn invalid_lengths_and_legal_predictions_fail_before_a_snapshot_escapes() {
    let model = example(&VALUES, [1., 0.]);
    for update in [Table::with_predictions, Table::with_logits] {
        for len in [0, 1, 3 * WIDTH - 1, 3 * WIDTH + 1] {
            assert_eq!(
                update(&model, &VALUES, &vec![1.; len]).unwrap_err(),
                Error::Dimensions
            );
        }
        let input = head([1., 3.]);
        assert_eq!(
            update(&model, &VALUES[..5], &input).unwrap_err(),
            Error::Dimensions
        );
        for invalid in [f64::NAN, f64::INFINITY] {
            assert_eq!(
                update(&model, &VALUES, &head([1., invalid])).unwrap_err(),
                Error::Model { state: 0 }
            );
            let mut values = VALUES;
            values[5] = invalid;
            assert_eq!(
                update(&model, &values, &input).unwrap_err(),
                Error::Model { state: 2 }
            );
        }
    }
    for invalid in [-1., -f64::MIN_POSITIVE, f64::NEG_INFINITY] {
        assert_eq!(
            model
                .with_predictions(&VALUES, &head([1., invalid]))
                .unwrap_err(),
            Error::Model { state: 0 }
        );
    }
    assert_eq!(model.weights, example(&VALUES, [1., 0.]).weights);
}

#[cfg(feature = "cuda")]
#[test]
fn actor_uploads_refresh_the_shortlist_and_leave_old_searches_usable() {
    let roots = [0, 0, 1, 2].map(Root::new);
    let cfg = Config {
        budget: 1,
        ..Config::default()
    };
    let base = example(&[0.; 6], [1., 0.]).into_cuda(0);
    let mut work = base.prepare(&roots, cfg).unwrap();
    let prior = work.run_columns().unwrap();
    let old = base.search_forest(&roots, cfg).unwrap();
    let updated = base.with_predictions(&VALUES, &head([0., 1.])).unwrap();
    let network = base
        .with_logits(&VALUES, &head([f64::NEG_INFINITY, 0.]))
        .unwrap();
    assert!(matches!(
        base.with_logits(&VALUES, &[1.; 3]),
        Err(Error::Dimensions)
    ));
    assert_eq!(work.run_columns().unwrap(), prior);
    drop(work);
    drop(base);
    let rebuilt = example(&VALUES, [0., 1.]).into_cuda(0);
    let expected = rebuilt.search_columns(&roots, cfg).unwrap();
    assert_ne!(prior.visits, expected.visits);
    assert_eq!(prior, old.columns().unwrap());
    for budget in [0, 1, 32] {
        let params = Config { budget, ..cfg };
        let direct = rebuilt.search_columns(&roots, params).unwrap();
        for table in [&updated, &network] {
            assert_eq!(table.search_columns(&roots, params).unwrap(), direct);
        }
    }
}

#[test]
fn clone_shares_every_plane_until_a_transformation_writes_it() {
    let original = example(&VALUES, [2., 3.]);
    let copy = original.clone();
    assert!(Arc::ptr_eq(&original.values, &copy.values));
    let shifted = copy
        .with_potential(&[[0.5, -0.5], [0.25, 0.5], [0., 0.]])
        .unwrap();
    assert!(Arc::ptr_eq(&original.index, &shifted.index));
    assert!(Arc::ptr_eq(&original.weights, &shifted.weights));
    assert!(!Arc::ptr_eq(&original.data, &shifted.data));
    assert!(!Arc::ptr_eq(&original.values, &shifted.values));
    assert_eq!(original.values(), VALUES);
    assert_ne!(shifted.values(), original.values());

    let single = original.to_f32().unwrap();
    let compensated = single.clone().with_compensated_backups();
    assert!(Arc::ptr_eq(&single.values, &compensated.values));
    assert!(Arc::ptr_eq(&single.index, &original.index));
}

#[test]
fn single_updates_normalize_before_rounding_and_preserve_support_and_storage() {
    let source = example(&[0.; 6], [3., 1.])
        .to_f32()
        .unwrap()
        .with_compensated_backups();
    let critic = source.with_values(&VALUES).unwrap();
    assert!(Arc::ptr_eq(&source.weights, &critic.weights));
    assert!(Arc::ptr_eq(&source.data, &critic.data));
    assert!(critic.compensated);
    let small = f64::from_bits(1);
    for pair in [
        [small, 2. * small],
        [f64::MAX, f64::MAX],
        [0., 0.],
        [0., 7.],
    ] {
        let changed = source.with_predictions(&VALUES, &head(pair)).unwrap();
        let expected = example(&VALUES, pair).to_f32().unwrap();
        assert_eq!(changed.weights, expected.weights);
        assert!(Arc::ptr_eq(&source.index, &changed.index));
        assert!(changed.compensated);
    }
    for invalid in [
        source.with_predictions(&VALUES, &head([1., 1e-100])),
        source.with_logits(&VALUES, &head([0., -200.])),
    ] {
        assert_eq!(invalid.unwrap_err(), Error::Model { state: 0 });
    }
    let mut large = VALUES;
    large[5] = f64::MAX;
    assert_eq!(
        source.with_values(&large).unwrap_err(),
        Error::Model { state: 2 }
    );
    assert_eq!(source.values(), &[0.; 6]);
}
