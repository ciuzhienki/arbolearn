//! Empirical returns on fixed trees, including ragged rows and chance.

use super::*;
use arbolearn::root::{TreeProfile, TreeRule};
use arbolearn::utility::GeneralSum;
use std::num::NonZeroU32;

type Pair = GeneralSum<2>;

#[test]
fn replay_horizon_keeps_one_prediction_and_weights_chance_by_probability() -> Result<(), Error> {
    let table = completion::game();
    let small = table.to_f32()?;
    let budgets = [1, 2, 3, 48];
    let roots: Vec<_> = budgets
        .into_iter()
        .cycle()
        .take(69)
        .map(|n| {
            let mut r = Root::new(0);
            r.budget = Some(n);
            r
        })
        .collect();
    let priors = [1., 0., 0.].repeat(roots.len());
    let first = TreeRule::empirical(NonZeroU32::MIN);
    let second = TreeRule::empirical(NonZeroU32::new(2).unwrap());
    let full = TreeRule::empirical(NonZeroU32::MAX);
    let rules = [second, full, first, second, Rule::GREEDY.into()];
    let mut host = table.search_forest(&roots, config(), 3)?;
    let mut compact = small.search_forest(&roots, config(), 2)?;
    for f in [&mut host, &mut compact] {
        let original = f.columns().clone();
        assert_eq!(
            f.revalue_profiles::<Pair, 1>([TreeProfile::new(full, first)], &priors, 2),
            Err(Error::Config)
        );
        let rows = f.revalue_many::<Pair, 5>(rules, &priors, 2)?;
        assert_eq!(rows.len(), roots.len());
        for (i, row) in rows.iter().enumerate() {
            let n = budgets[i % budgets.len()];
            let [mid, all, one, repeat, greedy] = row.branches[0].values;
            assert_eq!(mid, repeat);
            assert_eq!(one, GeneralSum([3.25, -0.375]));
            if n == 1 || n == 48 {
                // With full coverage the declared afterstate is the expectation of the two original successor predictions.
                assert_eq!(mid, one);
            } else {
                // At two and three visits only the common result has been seen. Give the afterstate its own single vote.
                let f = f64::from(n - 1) / f64::from(n);
                assert!((mid.0[0] - (3.25 + 0.25 * f)).abs() < 1e-12);
                assert!((mid.0[1] - (-0.375 - 0.125 * f)).abs() < 1e-12);
            }
            if n == 3 {
                assert_eq!(greedy, GeneralSum([4.5, -1.5]));
                assert_ne!(mid, all);
            }
            for p in 0..2 {
                assert!((all.0[p] - original.qvalues[6 * i + p]).abs() < 2e-6);
            }
        }
        let values = f.targets_parallel(second, Rule::GREEDY, 2)?;
        for (pair, row) in values.value.as_chunks::<2>().0.iter().zip(&rows) {
            assert_eq!(*pair, row.branches[0].values[0].0);
        }
        assert_eq!(f.columns(), &original);
    }
    #[cfg(feature = "cuda")]
    for (mut gpu, mut cpu) in [
        (table.cuda(0).search_forest(&roots, config())?, host),
        (small.cuda(0).search_forest(&roots, config())?, compact),
    ] {
        let expected = cpu.revalue_many::<Pair, 5>(rules, &priors, 1)?;
        assert_eq!(gpu.revalue_many(rules, &priors)?, expected);
        assert_eq!(
            gpu.targets(second, Rule::GREEDY)?,
            cpu.targets(second, Rule::GREEDY)?
        );
    }
    Ok(())
}

#[test]
fn full_empirical_replay_preserves_action_values_across_repeated_reads() -> Result<(), Error> {
    let first = TreeRule::empirical(NonZeroU32::MIN);
    let full = TreeRule::empirical(NonZeroU32::MAX);
    for chance in [true, false] {
        let model = table(chance);
        // State one is an afterstate in the stochastic model. A root readout requires a decision, including in mixed-depth batches.
        let roots = [Root::new(0), Root::new(usize::from(!chance))];
        let mut forest = model.search_forest(&roots, config(), 1)?;
        let prior = if chance {
            [0., 1., 0., 0., 0., 1., 0., 0.]
        } else {
            [0., 1., 0., 0., 0.125, 0.375, 0.125, 0.375]
        };
        let expected = forest.revalue_many::<Pair, 2>([full, first], &prior, 1)?;
        for row in &expected {
            for branch in &row.branches {
                for (v, q) in branch.values[0].0.into_iter().zip(branch.estimate.0) {
                    assert!((v - q).abs() < 1e-12);
                }
            }
        }
        assert_eq!(expected[0].branches[0].values[1].0, [50.5, -10.]);
        let _ = forest.targets(first, Rule::GREEDY)?;
        assert_eq!(forest.revalue_many([full, first], &prior, 2)?, expected);
    }
    Ok(())
}

#[test]
fn horizon_preserves_the_rule_and_both_actors_above_the_limit() -> Result<(), Error> {
    use arbolearn::root::{ChanceBackup, PriorUpdate};
    let table = completion::game();
    let small = table.to_f32()?;
    let roots = vec![Root::new(0); 35];
    let priors = [1., 0., 0.].repeat(roots.len());
    let two = NonZeroU32::new(2).unwrap();
    let three = NonZeroU32::new(3).unwrap();
    let base = TreeRule::from(Rule::Elite(2)).with_trace_decay(0.5);
    let prior = TreeRule {
        chance: ChanceBackup::Predicted,
        ..TreeRule::from(PriorUpdate::new(0.7))
    };
    let elite = TreeRule {
        chance: ChanceBackup::Predicted,
        ..base
    };
    let pair = |a: TreeRule, b: TreeRule, h| TreeProfile::new(a.with_horizon(h), b.with_horizon(h));
    let profiles = [
        pair(prior, elite, two),
        pair(prior, elite, three),
        pair(elite, prior, three),
        pair(elite, prior, two),
        pair(elite, prior, NonZeroU32::MAX),
    ];
    let mut host = table.search_forest(&roots, config(), 1)?;
    let mut compact = small.search_forest(&roots, config(), 1)?;
    let expected = host.revalue_profiles::<Pair, 5>(profiles, &priors, 2)?;
    let initial = GeneralSum([3.25, -0.375]);
    for row in &expected {
        let [a, b, c, d, e] = row.branches[0].values;
        assert_eq!(a, initial);
        assert_eq!(d, initial);
        // The second decision belongs to the opponent. Both replies have the same payoff. The elite rule mixes in its prediction.
        assert_eq!(b, GeneralSum([3.6875, -0.8125]));
        assert_eq!(c, GeneralSum([4.125, -1.25]));
        assert_eq!(c, e);
    }
    for f in [&mut host, &mut compact] {
        let columns = f.revalue_profiles::<Pair, 5>(profiles, &priors, 1)?;
        // The original running mean has the precision of its search.
        // All five new readouts here have exactly representable returns.
        for (i, (row, reference)) in columns.iter().zip(&expected).enumerate() {
            let b = &row.branches[0];
            assert_eq!(b.values, reference.branches[0].values);
            assert_eq!(b.estimate.0, f.columns().qvalues[i * 6..i * 6 + 2]);
        }
        let first = TreeRule::from(Rule::Elite(99)).with_horizon(NonZeroU32::MIN);
        for rule in [first, base.with_horizon(two), prior.with_horizon(two)] {
            assert_eq!(
                f.targets(rule, Rule::Visits)?.value,
                initial.0.repeat(roots.len())
            );
        }
        assert!(
            f.targets(TreeRule::from(Rule::Elite(99)), Rule::Visits)
                .is_err()
        );
    }
    #[cfg(feature = "cuda")]
    for (mut gpu, mut cpu) in [
        (table.cuda(0).search_forest(&roots, config())?, host),
        (small.cuda(0).search_forest(&roots, config())?, compact),
    ] {
        assert_eq!(
            gpu.revalue_profiles(profiles, &priors)?,
            cpu.revalue_profiles::<Pair, 5>(profiles, &priors, 2)?
        );
        for rule in [
            base.with_horizon(two),
            prior.with_horizon(two),
            base.with_horizon(three),
        ] {
            assert_eq!(
                gpu.targets(rule, Rule::Visits)?,
                cpu.targets(rule, Rule::Visits)?
            );
        }
    }
    Ok(())
}

#[test]
fn a_revisited_horizon_leaf_has_no_visit_mass_to_replay() -> Result<(), Error> {
    let state = |player, value: [f64; 2], child, reward: f64| State {
        player,
        chance: false,
        value: value.to_vec(),
        // Leave holes before the first link. Its slot can be nonzero even at a node where every visit chose the same action.
        actions: vec![
            None,
            None,
            Some(Edge {
                child,
                prior: 1.,
                reward: vec![reward, -reward],
                discount: 1.,
            }),
        ],
    };
    let game = Table::new(&[
        state(0, [0., 0.], 1, 1.),
        state(1, [41., -43.], 2, 2.),
        state(0, [5., -7.], 0, 50.),
    ])?;
    let cfg = Config {
        max_depth: Some(2),
        ..config()
    };
    let roots = [2, 3, 17].map(|n| {
        let mut root = Root::new(0);
        root.budget = Some(n);
        root
    });
    let small = game.to_f32()?;
    let expected = [8., -10.].repeat(roots.len());
    for mut forest in [
        game.search_forest(&roots, cfg, 1)?,
        small.search_forest(&roots, cfg, 1)?,
    ] {
        for inner in [Rule::Visits, Rule::Argmax, Rule::GREEDY, Rule::Visits] {
            let labels = forest.targets(inner, Rule::Visits)?;
            assert_eq!(labels.value, expected);
            assert_eq!(labels.policy, [0., 0., 1.].repeat(roots.len()));
        }
    }
    #[cfg(feature = "cuda")]
    for mut forest in [
        game.cuda(0).search_forest(&roots, cfg)?,
        small.cuda(0).search_forest(&roots, cfg)?,
    ] {
        for inner in [Rule::Visits, Rule::Argmax, Rule::GREEDY, Rule::Visits] {
            assert_eq!(forest.targets(inner, Rule::Visits)?.value, expected);
        }
    }
    Ok(())
}
