//! A fixed afterstate with a decision for a different actor, a rare payoff, and a zero-mass outcome.

use super::*;
use arbolearn::root::{ChanceBackup, TreeRule};

pub(super) fn game() -> Table {
    let edge = |child, prior, reward: [f64; 2], discount| {
        Some(Edge {
            child,
            prior,
            reward: reward.to_vec(),
            discount,
        })
    };
    let end = edge(3, 1., [8., -6.], 1.);
    Table::new(&[
        State {
            player: 0,
            chance: false,
            value: vec![0.; 2],
            actions: vec![edge(1, 1., [2., -1.], 0.5), None, None],
        },
        State {
            player: 0,
            chance: true,
            value: vec![2.5, 1.25],
            actions: vec![
                edge(2, 7., [1., 2.], 0.5),
                edge(3, 1., [-1., 3.], 0.),
                edge(3, 0., [77., -77.], 0.),
            ],
        },
        State {
            player: 1,
            chance: false,
            value: vec![4., -2.],
            actions: vec![end.clone(), end, None],
        },
        State {
            player: 0,
            chance: false,
            value: vec![0.; 2],
            actions: vec![None; 3],
        },
    ])
    .unwrap()
}

#[test]
fn incomplete_nodes_preserve_predictions_only_when_requested() {
    let model = game();
    let roots = [1, 2, 3, 48].map(|n| {
        let mut r = Root::new(0);
        r.budget = Some(n);
        r
    });
    let mut forest = model.search_forest(&roots, config(), 2).unwrap();
    let original = forest.columns().clone();
    #[cfg(feature = "cuda")]
    let mut gpu = model.cuda(0).search_forest(&roots, config()).unwrap();
    for (chance, keep_prediction, second, third) in [
        (ChanceBackup::Observed, false, [3.5, -0.5], [4.5, -1.5]),
        (
            ChanceBackup::Predicted,
            false,
            [3.25, -0.375],
            [4.125, -1.25],
        ),
        (ChanceBackup::Observed, true, [3.5, -0.5], [3.5, -0.5]),
        (
            ChanceBackup::Predicted,
            true,
            [3.25, -0.375],
            [3.25, -0.375],
        ),
        (ChanceBackup::Observed, false, [3.5, -0.5], [4.5, -1.5]),
    ] {
        let expected = [[3.25, -0.375], second, third, [4.125, -1.25]];
        for decision in [
            Rule::GREEDY.into(),
            Rule::Argmax.into(),
            Rule::Visits.into(),
            Rule::Elite(1).into(),
            Rule::Boltzmann(0.8).into(),
            arbolearn::root::PriorUpdate::new(3.)
                .with_max_kl(0.05)
                .into(),
        ] {
            let rule = TreeRule {
                decision,
                chance,
                keep_prediction,
                prior_coverage: false,
                trace_decay: 1.,
                horizon: None,
                empirical_backup: false,
            };
            let joint = forest.targets_parallel(rule, Rule::GREEDY, 2).unwrap();
            assert_eq!(joint.value, expected.concat(), "{rule:?}");
            assert_eq!(forest.targets(rule, Rule::GREEDY).unwrap(), joint);
            #[cfg(feature = "cuda")]
            assert_eq!(gpu.targets(rule, Rule::GREEDY).unwrap(), joint);
            for p in 0..2 {
                let expected = expected.map(|v| v[p]);
                let values = forest
                    .revalue(p, rule)
                    .unwrap()
                    .values(Rule::Visits, 1)
                    .unwrap();
                assert_eq!(values, expected);
                #[cfg(feature = "cuda")]
                assert_eq!(
                    gpu.revalue(p, rule).unwrap().values(Rule::Visits).unwrap(),
                    expected
                );
            }
        }
    }
    assert_eq!(forest.columns(), &original);
}

#[test]
fn trace_weight_is_per_decision_for_each_coordinate() -> Result<(), Error> {
    use arbolearn::root::TreePolicy;
    use arbolearn::utility::{ActionEstimate, GeneralSum};
    let model = game();
    let roots = [1, 2, 3, 48].map(|n| {
        let mut r = Root::new(0);
        r.budget = Some(n);
        r
    });
    let actions = [Some(0); 4];
    let mut forest = model.search_forest(&roots, config(), 2)?;
    let original = forest.columns().clone();
    #[cfg(feature = "cuda")]
    let mut gpu = model.cuda(0).search_forest(&roots, config())?;
    let base = TreePolicy::new(
        Rule::Visits.with_chance(ChanceBackup::Predicted),
        Rule::Visits,
    );
    for (w, coverage) in [
        (0., false),
        (0.25, true),
        (1., false),
        (1., true),
        (0.5, false),
        (0., true),
    ] {
        let mut rule = base.with_trace_decay(w);
        if coverage {
            rule = rule.with_prior_coverage();
        }
        // Two 1/2 discounts, one 7/8 chance event, and a single interior decision.
        let q = |x| [3.25 + 0.875 * x, -0.375 - 0.875 * x];
        let partial = if coverage { 0.5 * w } else { w };
        let values = [q(0.), q(0.), q(partial), q(w)];
        let expected = values.map(|v| ActionEstimate {
            probability: 1.,
            value: GeneralSum(v),
            q: GeneralSum(v),
        });
        let joint = forest.targets(rule.interior, rule.root)?;
        assert_eq!(joint.value, values.concat());
        assert_eq!(
            forest.tree_estimates::<GeneralSum<2>>(rule, &actions, 2)?,
            expected
        );
        #[cfg(feature = "cuda")]
        {
            assert_eq!(gpu.targets(rule.interior, rule.root)?, joint);
            assert_eq!(
                gpu.tree_estimates::<GeneralSum<2>>(rule, &actions)?,
                expected
            );
        }
    }
    for w in [-0.1, 1.01, f64::NAN, f64::INFINITY] {
        let rule = base.with_trace_decay(w);
        assert!(matches!(
            forest.revalue(0, rule.interior),
            Err(Error::Config)
        ));
        assert!(matches!(
            forest.targets(rule.interior, rule.root),
            Err(Error::Config)
        ));
        #[cfg(feature = "cuda")]
        {
            assert!(matches!(gpu.revalue(0, rule.interior), Err(Error::Config)));
            assert!(matches!(
                gpu.targets(rule.interior, rule.root),
                Err(Error::Config)
            ));
        }
    }
    assert_eq!(forest.columns(), &original);
    Ok(())
}

#[test]
fn consecutive_decisions_compose_search_and_readout_decay() -> Result<(), Error> {
    let state = |player, value: [f64; 2], next: Option<(usize, [f64; 2], f64)>| State {
        player,
        chance: false,
        value: value.to_vec(),
        actions: vec![next.map(|(child, reward, discount)| Edge {
            child,
            prior: 1.,
            reward: reward.to_vec(),
            discount,
        })],
    };
    let model = Table::new(&[
        state(0, [0.; 2], Some((1, [1., -2.], 0.5))),
        state(1, [4., 3.], Some((2, [-1., 0.], 0.25))),
        state(0, [0., 8.], Some((3, [8., 4.], 0.))),
        state(1, [0.; 2], None),
    ])?;
    for trace_decay in [0., 0.5, 1.] {
        let cfg = Config {
            trace_decay,
            budget: 5,
            ..config()
        };
        let mut cpu = model.search_forest(&[Root::new(0)], cfg, 1)?;
        #[cfg(feature = "cuda")]
        let mut gpu = model.cuda(0).search_forest(&[Root::new(0)], cfg)?;
        for readout in [1., 0.3, 0., 0.7] {
            let rule = TreeRule::default().with_trace_decay(readout);
            let w = readout * trace_decay;
            // The two-step contribution to each player's return has weight w².
            let exact = [3. - 2.5 * w + w * w, -0.5 - 0.5 * w - 0.5 * w * w];
            let check = |values: Vec<f64>| {
                assert_eq!(values.len(), 2);
                for (v, e) in values.into_iter().zip(exact) {
                    assert!((v - e).abs() < 1e-12, "{trace_decay} {readout}: {v} vs {e}");
                }
            };
            check(cpu.targets(rule, Rule::Visits)?.value);
            #[cfg(feature = "cuda")]
            check(gpu.targets(rule, Rule::Visits)?.value);
        }
    }
    Ok(())
}

#[test]
fn private_tails_keep_policy_scratch_and_chance_corrections_in_the_owning_lane() -> Result<(), Error>
{
    use arbolearn::root::{PriorUpdate, PriorValue};
    let model = game();
    let single = model.to_f32()?;
    let mut roots = Vec::new();
    for i in 0..67 {
        let mut root = Root::new(if i % 5 == 0 { 2 } else { 0 });
        root.budget = Some([1, 2, 19, 3, 6, 4, 16][i % 7]);
        root.seed = Some((i * 391 + 7) as u64);
        roots.push(root);
    }
    let update = PriorUpdate::new(0.4).with_value(PriorValue::Transfer);
    let cfg = Config {
        gumbel_scale: 0.45,
        ..config()
    };
    let priors = (0..roots.len())
        .flat_map(|i| [i as f64 + 1., 4., 2.])
        .collect::<Vec<_>>();
    let mut wide = model.search_forest(&roots, cfg, 3)?;
    let mut narrow = single.search_forest(&roots, cfg, 1)?;
    #[cfg(feature = "cuda")]
    let mut device = [
        model.cuda(0).search_forest(&roots, cfg)?,
        single.cuda(0).search_forest(&roots, cfg)?,
    ];
    for choose in [true, false, true] {
        let rule = TreeRule {
            chance: if choose {
                ChanceBackup::Predicted
            } else {
                ChanceBackup::Observed
            },
            keep_prediction: choose,
            decision: update.into(),
            prior_coverage: false,
            trace_decay: 0.75,
            horizon: None,
            empirical_backup: false,
        };
        for (is_single, batch) in [(false, &mut wide), (true, &mut narrow)] {
            let result = batch.prior_decisions(rule, &priors, update, 3)?;
            let got = result.labels();
            for (i, root) in roots.iter().enumerate() {
                let one = std::slice::from_ref(root);
                let mut forest = if is_single {
                    single.search_forest(one, cfg, 1)?
                } else {
                    model.search_forest(one, cfg, 1)?
                };
                let expected = forest.prior_targets(rule, &priors[3 * i..3 * i + 3], update, 1)?;
                assert_eq!(got.policy[3 * i..3 * i + 3], expected.policy);
                assert_eq!(got.value[2 * i..2 * i + 2], expected.value);
            }
            #[cfg(feature = "cuda")]
            super::critic::compare(
                &device[usize::from(is_single)].prior_decisions(rule, &priors, update)?,
                &result,
            )?;
        }
    }
    Ok(())
}

#[test]
fn tiny_unvisited_mass_survives_normalization_and_padded_actions() -> Result<(), Error> {
    let huge = 2f64.powi(100);
    let edge = |child, prior| {
        Some(Edge {
            child,
            prior,
            reward: vec![0.],
            discount: 1.,
        })
    };
    let model = Table::new(&[
        State {
            player: 0,
            chance: false,
            value: vec![0.],
            actions: vec![edge(1, 1.), None, None],
        },
        State {
            player: 0,
            chance: false,
            value: vec![huge],
            actions: vec![edge(2, 1.), None, edge(2, huge.recip())],
        },
        State {
            player: 0,
            chance: false,
            value: vec![0.],
            actions: vec![None; 3],
        },
    ])?;
    let mut row = Root::new(0);
    row.budget = Some(2);
    let rows = [row];
    let compact = model.to_f32()?;
    let mut full = model.search_forest(&rows, config(), 1)?;
    let mut small = compact.search_forest(&rows, config(), 1)?;
    #[cfg(feature = "cuda")]
    let mut gpu = compact.cuda(0).search_forest(&rows, config())?;
    for inner in [
        TreeRule::from(Rule::Visits),
        TreeRule::from(arbolearn::root::PriorUpdate::new(1.)),
    ] {
        for (rule, expected) in [(inner, 0.), (inner.with_prior_coverage(), 1.), (inner, 0.)] {
            let targets = full.targets(rule, Rule::Visits)?;
            assert_eq!(targets.value, [expected]);
            assert_eq!(small.targets(rule, Rule::Visits)?, targets);
            #[cfg(feature = "cuda")]
            assert_eq!(gpu.targets(rule, Rule::Visits)?, targets);
        }
    }
    Ok(())
}

#[test]
fn chance_payoffs_are_probabilities_even_under_a_visit_rule() -> Result<(), Error> {
    let edge = |child, reward| {
        Some(Edge {
            child,
            prior: 1.,
            reward: vec![reward],
            discount: 1.,
        })
    };
    let table = Table::new(&[
        State {
            player: 0,
            chance: false,
            value: vec![0.],
            actions: vec![edge(1, 0.), None, None, None],
        },
        State {
            player: 0,
            chance: true,
            value: vec![0.],
            actions: [1e18, 3., -1e18, -2.].map(|x| edge(2, x)).to_vec(),
        },
        State {
            player: 0,
            chance: false,
            value: vec![0.],
            actions: vec![None; 4],
        },
    ])?;
    let roots = [Root::new(0)];
    let config = Config {
        budget: 5,
        ..config()
    };
    let mut forest = table.search_forest(&roots, config, 1)?;
    #[cfg(feature = "cuda")]
    let mut gpu = table.cuda(0).search_forest(&roots, config)?;
    // The same chance node as a root reports both the live value and
    // the conditional expectation, including before the first visit.
    let mut chance = Root::new(1);
    chance.budget = Some(4);
    let mut empty = Root::new(1);
    empty.budget = Some(0);
    let chances = [chance, empty];
    let columns = table.search_columns(&chances, config, 1)?;
    assert_eq!(columns.value, [0.2, 0.]);
    assert_eq!(columns.policy_value, [0.25, 0.]);
    #[cfg(feature = "cuda")]
    assert_eq!(
        table.cuda(0).search_forest(&chances, config)?.columns()?,
        columns
    );
    // Five visits, including the initial zero prediction.
    assert_eq!(forest.columns().qvalues[0], 0.2);
    #[cfg(feature = "cuda")]
    assert_eq!(gpu.columns()?.qvalues[0], 0.2);
    for decision in [Rule::Visits, Rule::GREEDY, Rule::Boltzmann(1.)] {
        for chance in [ChanceBackup::Predicted, ChanceBackup::Observed] {
            let rule = decision.with_chance(chance);
            let targets = forest.targets(rule, Rule::GREEDY)?;
            assert_eq!(targets.value, [0.25]);
            #[cfg(feature = "cuda")]
            assert_eq!(gpu.targets(rule, Rule::GREEDY)?, targets);
        }
    }
    Ok(())
}
