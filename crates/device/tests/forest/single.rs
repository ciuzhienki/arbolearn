//! Frozen single-precision planes, including mixed blocks and repeated reads.

use super::*;
use arbolearn::root::{ChanceBackup, TreeRule};

fn budget(n: u32) -> Root {
    let mut row = Root::new(0);
    row.budget = Some(n);
    row
}

#[test]
fn compact_chance_trees_preserve_zero_mass_and_original_predictions() -> Result<(), Error> {
    let model = completion::game();
    let single = model.to_f32()?;
    let rows = [1, 2, 3, 4, 48].map(budget);
    let cfg = config();
    let raw = single.search_columns(&rows, cfg, 1)?;
    let mut full = model.search_forest(&rows, cfg, 1)?;
    let mut compact = single.search_forest(&rows, cfg, 1)?;
    assert!(compact.tree_bytes() < full.tree_bytes());
    assert_eq!(compact.columns(), &raw);
    assert_eq!(raw.visits, full.columns().visits);
    #[cfg(feature = "cuda")]
    let mut gpu = single.cuda(0).search_forest(&rows, cfg)?;
    for (chance, keep_prediction, trace_decay, prior_coverage) in [
        (ChanceBackup::Observed, false, 1., false),
        (ChanceBackup::Predicted, true, 1., false),
        (ChanceBackup::Predicted, true, 0.5, true),
        (ChanceBackup::Predicted, true, 0.5, false),
        (ChanceBackup::Predicted, false, 0.25, false),
        (ChanceBackup::Observed, false, 0., false),
        (ChanceBackup::Observed, true, 1., false),
        (ChanceBackup::Predicted, false, 1., true),
        (ChanceBackup::Predicted, false, 1., false),
        (ChanceBackup::Observed, false, 1., false),
    ] {
        let inner = TreeRule {
            decision: Rule::GREEDY.into(),
            chance,
            keep_prediction,
            prior_coverage,
            trace_decay,
            horizon: None,
            empirical_backup: false,
        };
        let expected = full.targets(inner, Rule::Visits)?;
        assert_eq!(compact.targets_parallel(inner, Rule::Visits, 2)?, expected);
        #[cfg(feature = "cuda")]
        assert_eq!(gpu.targets(inner, Rule::Visits)?, expected);
        for p in 0..2 {
            let coordinate = full.revalue(p, inner)?;
            assert_eq!(compact.revalue_parallel(p, inner, 3)?, coordinate);
            #[cfg(feature = "cuda")]
            assert_eq!(
                gpu.revalue(p, inner)?.values(Rule::Visits)?,
                coordinate.values(Rule::Visits, 1)?
            );
        }
    }
    assert_eq!(compact.into_columns(), raw);
    #[cfg(feature = "cuda")]
    assert_eq!(gpu.columns()?, raw);
    Ok(())
}

#[test]
fn compact_decisions_change_actor_and_keep_the_same_order_across_passes() -> Result<(), Error> {
    let rows: Vec<_> = (0..137)
        .map(|i| {
            let mut row = budget(if i % 67 == 0 { 24 } else { 1 });
            row.state = usize::from(i % 3 == 0);
            row
        })
        .collect();
    let packed = table(false).to_f32()?;
    for single in [packed.clone(), packed.with_compensated_backups()] {
        for max_depth in [None, Some(1)] {
            let cfg = Config {
                max_depth,
                trace_decay: 0.5,
                ..config()
            };
            let mut one = single.search_forest(&rows, cfg, 1)?;
            let mut many = single.search_forest(&rows, cfg, 4)?;
            let original = many.columns().clone();
            if max_depth == Some(1) {
                assert_eq!(many.tree_bytes(), rows.len() * size_of::<u32>());
            }
            #[cfg(feature = "cuda")]
            let mut gpu = single.cuda(0).search_forest(&rows, cfg)?;
            let actors: Vec<_> = rows.iter().map(|row| row.state).collect();
            for inner in [
                Rule::Visits,
                Rule::Boltzmann(0.7),
                Rule::EpsilonGreedy(0.5),
                Rule::GREEDY,
                Rule::Visits,
            ] {
                let [a, b] = [0, 1].map(|p| one.revalue(p, inner).unwrap());
                for outer in [Rule::Visits, Rule::Boltzmann(0.3)] {
                    let reference = joint::reference(&actors, [&a, &b], outer);
                    let got = many.targets_parallel(inner, outer, 4)?;
                    joint::compare(&got, &reference);
                    #[cfg(feature = "cuda")]
                    joint::compare(&gpu.targets(inner, outer)?, &reference);
                }
            }
            assert_eq!(many.columns(), &original);
        }
    }
    Ok(())
}

fn fractional() -> Table {
    let edge = Some(Edge {
        child: 1,
        prior: 1.,
        reward: vec![0.1, 0.3],
        discount: 0.65,
    });
    Table::new(&[
        State {
            player: 0,
            chance: false,
            value: vec![2., -3.],
            actions: vec![edge.clone(), None, edge.clone(), edge],
        },
        State {
            player: 1,
            chance: false,
            value: vec![0.2, 0.9],
            actions: vec![None; 4],
        },
    ])
    .unwrap()
}

#[test]
fn one_visit_stays_rounded_even_among_deeper_lanes() -> Result<(), Error> {
    let single = fractional().to_f32()?;
    let mut rows = vec![budget(1); 139];
    let cfg = config();
    let one = single
        .search_forest(&rows, cfg, 1)?
        .targets(Rule::GREEDY, Rule::Visits)?;
    assert_ne!(one.value[0], 0.1f32 as f64 + 0.65f32 as f64 * 0.2f32 as f64);
    // CPU and CUDA may use a different multiply-add contraction.
    // Compare against the unmodified report on each device.
    #[cfg(feature = "cuda")]
    let device = single.cuda(0);
    #[cfg(feature = "cuda")]
    let unit = device
        .search_forest(&rows, cfg)?
        .targets(Rule::GREEDY, Rule::Visits)?;
    for row in [0, 35, 138] {
        rows[row] = budget(24);
        let mut mixed = single.search_forest(&rows, cfg, 4)?;
        let actual = mixed.targets_parallel(Rule::GREEDY, Rule::Visits, 3)?;
        for (i, (x, y)) in one
            .value
            .as_chunks::<2>()
            .0
            .iter()
            .zip(actual.value.as_chunks::<2>().0)
            .enumerate()
        {
            if i != row {
                assert_eq!(x, y);
            }
        }
        #[cfg(feature = "cuda")]
        {
            let mut saved = device.search_forest(&rows, cfg)?;
            let got = saved.targets(Rule::GREEDY, Rule::Visits)?;
            let columns = saved.columns()?;
            assert_eq!(got.policy, actual.policy);
            for i in 0..rows.len() {
                if i != row {
                    let slot = columns.action[i] as usize;
                    for p in 0..2 {
                        let v = got.value[2 * i + p];
                        assert_eq!(v, unit.value[2 * i + p]);
                        assert_eq!(v, columns.qvalues[8 * i + slot * 2 + p]);
                    }
                }
            }
        }
        rows[row] = budget(1);
    }
    Ok(())
}

#[test]
fn readout_normalizes_thirds_without_rewriting_raw_columns() -> Result<(), Error> {
    let single = fractional().to_f32()?;
    let rows = [0, 1, 24].map(budget);
    for max_depth in [None, Some(1)] {
        let cfg = Config {
            max_depth,
            ..Config::default()
        };
        let forest = single.search_forest(&rows, cfg, 1)?;
        let raw = forest.columns().clone();
        assert_ne!(raw.improved[..4].iter().sum::<f64>(), 1.);
        let decisions = forest.improved_decisions()?;
        let labels = decisions.labels();
        assert_eq!(labels.policy[..4], [1. / 3., 0., 1. / 3., 1. / 3.]);
        for (i, prob) in labels.policy.as_chunks::<4>().0.iter().enumerate() {
            assert!((prob.iter().sum::<f64>() - 1.).abs() < 1e-15);
            for p in 0..2 {
                let q = std::array::from_fn::<_, 4, _>(|a| raw.qvalues[8 * i + 2 * a + p]);
                assert_eq!(
                    labels.value[2 * i + p],
                    arbolearn::root::evaluate_policy(prob, &q).unwrap()
                );
            }
        }
        assert_eq!(raw.normalized_improved_decisions(1e-6)?.labels(), labels);
        assert!(raw.normalized_improved_decisions(1e-10).is_err());
        assert_eq!(forest.into_columns(), raw);
        #[cfg(feature = "cuda")]
        {
            let gpu = single.cuda(0);
            let mut workspace = gpu.prepare(&rows, cfg)?;
            let saved = workspace.run_decisions()?;
            let gpu_columns = workspace.run_columns()?;
            let from_report = gpu_columns.normalized_improved_decisions(1e-6)?;
            critic::compare(&saved, &from_report)?;
            let retained = gpu.search_forest(&rows, cfg)?;
            critic::compare(&retained.improved_decisions()?, &from_report)?;
            assert_eq!(retained.columns()?, gpu_columns);
        }
    }
    Ok(())
}

#[test]
fn a_constant_coordinate_survives_normalization_exactly() -> Result<(), Error> {
    let leaf = Some(Edge {
        child: 1,
        prior: 1.,
        reward: vec![1., -1.],
        discount: 0.,
    });
    let mut actions = vec![leaf; 7];
    actions[2] = None;
    let model = Table::new(&[
        State {
            player: 0,
            chance: false,
            value: vec![1., -1.],
            actions,
        },
        State {
            player: 1,
            chance: false,
            value: vec![0., 0.],
            actions: vec![None; 7],
        },
    ])?
    .to_f32()?;
    let roots = [budget(0), budget(6)];
    let cfg = Config::default();
    let forest = model.search_forest(&roots, cfg, 1)?;
    let decisions = forest.improved_decisions()?;
    assert_eq!(decisions.labels().value, [1., -1., 1., -1.]);
    for p in decisions.labels().policy.as_chunks::<7>().0 {
        assert_eq!(p[2], 0.);
        assert_eq!(p[3], 1. / 6.);
    }
    #[cfg(feature = "cuda")]
    {
        let gpu = model
            .cuda(0)
            .search_forest(&roots, cfg)?
            .improved_decisions()?;
        let labels = gpu.read()?;
        assert_eq!(labels.policy.as_slice(), decisions.labels().policy);
        assert_eq!(labels.value.as_slice(), decisions.labels().value);
    }
    Ok(())
}

#[test]
fn normalization_checks_shape_and_support_before_reading_coordinates() -> Result<(), Error> {
    let single = fractional().to_f32()?;
    let report = single.search_columns(&[budget(0), budget(1)], config(), 1)?;
    for field in ["actions", "players", "qvalues", "policy_value", "improved"] {
        let mut bad = report.clone();
        match field {
            "actions" => bad.actions = usize::MAX,
            "players" => bad.players = 0,
            "qvalues" => {
                bad.qvalues.pop();
            }
            "policy_value" => {
                bad.policy_value.clear();
            }
            _ => {
                bad.improved.pop();
            }
        }
        assert_eq!(
            bad.normalized_improved_decisions(1e-6).err(),
            Some(Error::Dimensions)
        );
    }
    let mut padded = report;
    padded.qvalues[2] = f64::NAN;
    padded.normalized_improved_decisions(1e-6)?;
    padded.qvalues[0] = f64::NAN;
    assert_eq!(
        padded.normalized_improved_decisions(1e-6).err(),
        Some(Error::Numerical { row: 0 })
    );
    Ok(())
}

// Visiting one of two identical successors twice must not break an exact tie
// when this readout keeps their initial values. Replaying an edge in f64 has
// a different result from rounding the first visit to f32.
#[test]
fn predictions_tie_even_if_only_one_successor_was_expanded() -> Result<(), Error> {
    let row = |player, value: [f64; 2], action: Option<Edge>| State {
        player,
        chance: false,
        value: value.to_vec(),
        actions: vec![action.clone(), action],
    };
    let edge = |child, r: [f64; 2], discount| {
        Some(Edge {
            child,
            prior: 1.,
            reward: r.to_vec(),
            discount,
        })
    };
    let single = Table::new(&[
        row(0, [0.; 2], edge(1, [0.1, 0.3], 0.65)),
        row(1, [0.2, 0.9], edge(2, [-3., -1.], 1.)),
        row(0, [0.; 2], None),
    ])?
    .to_f32()?;
    let rows = [2, 3].map(budget);
    let cfg = config();
    let mut cpu = single.search_forest(&rows, cfg, 1)?;
    assert_eq!(cpu.columns().visits[..2], [1, 1]);
    assert!(matches!(cpu.columns().visits[2..], [2, 1] | [1, 2]));
    #[cfg(feature = "cuda")]
    let mut gpu = single.cuda(0).search_forest(&rows, cfg)?;
    for rule in [
        TreeRule::default().with_trace_decay(0.),
        TreeRule {
            keep_prediction: true,
            ..Default::default()
        },
    ] {
        let v = cpu.targets(rule, Rule::GREEDY)?;
        assert_eq!(v.policy, [0.5; 4]);
        assert_eq!(&v.value[..2], &v.value[2..]);
        #[cfg(feature = "cuda")]
        {
            let v = gpu.targets(rule, Rule::GREEDY)?;
            assert_eq!(v.policy, [0.5; 4]);
            assert_eq!(&v.value[..2], &v.value[2..]);
        }
    }
    Ok(())
}

#[test]
fn unmodified_afterstate_prediction_keeps_the_first_visit_tie() -> Result<(), Error> {
    let row = |chance, prediction, action: Option<Edge>| State {
        player: 0,
        chance,
        value: vec![prediction],
        actions: vec![action.clone(), action],
    };
    let edge = |child, reward| {
        Some(Edge {
            child,
            prior: 1.,
            reward: vec![reward],
            discount: 1.,
        })
    };
    let rows = [budget(2), budget(3)];
    let cfg = config();
    let rule = Rule::GREEDY.with_chance(ChanceBackup::Predicted);
    // With two visits the expanded afterstate has one known outcome.
    // Its first and revised returns are equal, so the correction is
    // exactly zero even when the outcome differs from the prediction.
    for (chance, reward) in [(true, -3.), (false, 0.2)] {
        let single = Table::new(&[
            row(false, 0., edge(1, 0.1)),
            row(chance, 0.2, edge(2, reward)),
            row(false, 0., None),
        ])?
        .to_f32()?;
        let mut host = single.search_forest(&rows, cfg, 1)?;
        assert_eq!(host.columns().visits[..2], [1, 1]);
        assert!(matches!(host.columns().visits[2..], [2, 1] | [1, 2]));
        let want = [f64::from(0.1_f32 + 0.2_f32); 4];
        let got = host.revalue(0, rule)?;
        assert_eq!(got.scores, want, "chance={chance}");
        let labels = host.targets(rule, Rule::GREEDY)?;
        assert_eq!(labels.policy, [0.5; 4]);
        #[cfg(feature = "cuda")]
        {
            let mut gpu = single.cuda(0).search_forest(&rows, cfg)?;
            assert_eq!(gpu.targets(rule, Rule::GREEDY)?, labels);
        }
    }
    Ok(())
}
