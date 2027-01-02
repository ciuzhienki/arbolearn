//! Compare compact action queries with all probabilities and all actor projections.

use super::*;
use arbolearn::root::{Selection, TreePolicy};
use arbolearn::utility::{ActionEstimate, GeneralSum, ZeroSum};
use arbolearn_device::Forest;

type Estimate = ActionEstimate<GeneralSum<2>>;

#[test]
fn an_on_policy_replay_keeps_a_unit_ratio_even_at_a_large_baseline() {
    use arbolearn::{rl::planning::Play, rng::Rng, utility::Backup};
    use arbolearn_device::{Columns, Outcome};

    let baseline = 2_f64.powi(60);
    let row = Outcome {
        action: Some(1),
        visits: vec![2, 3, 1],
        value: vec![baseline],
        improved: vec![2. / 6., 3. / 6., 1. / 6.],
        policy_value: vec![baseline],
        qvalues: vec![vec![baseline]; 3],
    };
    let columns = Columns {
        actions: 3,
        players: 1,
        action: vec![1],
        visits: row.visits.clone(),
        value: row.value.clone(),
        improved: row.improved.clone(),
        policy_value: row.policy_value.clone(),
        qvalues: row.qvalues.iter().flatten().copied().collect(),
    };
    let (slot, behavior) = Play::Improved
        .draw_slot(row.action, &row.improved, &mut Rng::new(4))
        .unwrap();
    assert_eq!(slot, 1);
    assert!(behavior > row.improved[slot]);
    let estimate = row.action_estimate(slot, 0).unwrap();
    assert_eq!(columns.action_estimate(0, slot, 0), Some(estimate));
    assert_eq!(estimate.probability, behavior);
    let terminal = Backup {
        reward: 0.,
        discount: 0.,
    };
    assert_eq!(estimate.vtrace(behavior).edge(terminal).unwrap().reward, 0.);
}

#[test]
fn masked_queries_use_the_sampling_law_of_their_own_backend() -> Result<(), Error> {
    use arbolearn::rl::planning::Play;

    let model = table(false);
    let compact = model.to_f32()?;
    let roots = [0; 3].map(|_| {
        let mut root = Root::new(1);
        root.exclude = vec![2];
        root
    });
    let slots = [Some(0), Some(1), None];
    let rules = TreePolicy::new(Rule::Visits, Rule::EpsilonGreedy(0.25));
    let check = |labels: arbolearn_device::VectorTargets, found: Vec<Estimate>| {
        for (i, slot) in slots.into_iter().enumerate() {
            let weights = &labels.policy[4 * i..4 * (i + 1)];
            assert_eq!(weights[2], 0.);
            let v = GeneralSum([labels.value[2 * i], labels.value[2 * i + 1]]);
            if let Some(a) = slot {
                let p = Play::Improved.slot_probability(a, weights, a).unwrap();
                assert_ne!(p, weights[a]);
                assert_eq!(found[i].probability, p);
                assert_eq!(found[i].q.0, RETURNS[a]);
                assert_eq!(found[i].value, v);
            } else {
                assert_eq!(found[i], ActionEstimate::bootstrap(v));
            }
        }
    };
    for max_depth in [Some(1), None] {
        let cfg = Config {
            max_depth,
            ..config()
        };
        for mut forest in [
            model.search_forest(&roots, cfg, 1)?,
            compact.search_forest(&roots, cfg, 1)?,
        ] {
            check(
                forest.targets(rules.interior, rules.root)?,
                forest.tree_estimates(rules, &slots, 1)?,
            );
        }
        #[cfg(feature = "cuda")]
        for mut forest in [
            model.cuda(0).search_forest(&roots, cfg)?,
            compact.cuda(0).search_forest(&roots, cfg)?,
        ] {
            check(
                forest.targets(rules.interior, rules.root)?,
                forest.tree_estimates(rules, &slots)?,
            );
        }
    }
    Ok(())
}

fn expected(f: &mut Forest, rules: TreePolicy, queries: &[Option<usize>]) -> Vec<Estimate> {
    let all = f.targets(rules.interior, rules.root).unwrap();
    let scores = [0, 1].map(|p| f.revalue(p, rules.interior).unwrap());
    queries
        .iter()
        .enumerate()
        .map(|(row, action)| {
            let v = GeneralSum([all.value[2 * row], all.value[2 * row + 1]]);
            let Some(slot) = action else {
                return ActionEstimate::bootstrap(v);
            };
            let first = row * all.actions;
            let weights = &all.policy[first..first + all.actions];
            let i = first + slot;
            assert!(scores[0].eligible[i]);
            ActionEstimate {
                value: v,
                q: GeneralSum(scores.each_ref().map(|column| column.scores[i])),
                probability: Selection::Sample
                    .probability(weights.iter().copied(), *slot)
                    .unwrap(),
            }
        })
        .collect()
}

fn check(a: &[Estimate], b: &[Estimate]) {
    assert_eq!(a.len(), b.len());
    for (row, (x, y)) in a.iter().zip(b).enumerate() {
        for (l, r) in x
            .value
            .0
            .into_iter()
            .zip(y.value.0)
            .chain(x.q.0.into_iter().zip(y.q.0))
            .chain([(x.probability, y.probability)])
        {
            assert!((l - r).abs() < 1e-11, "row {row} {x:?} vs {y:?}");
        }
    }
}

#[test]
fn estimates_keep_both_payoffs_for_zero_mass_and_skip_bootstrap_slots() -> Result<(), Error> {
    let roots = (0..73)
        .map(|i| {
            let mut root = Root::new(usize::from(i % 3 != 0));
            if i % 3 == 0 && i % 2 == 0 {
                root.budget = Some(1);
            }
            root
        })
        .collect::<Vec<_>>();
    let actions = (0..roots.len())
        .map(|i| {
            if i % 5 == 2 {
                None
            } else if i % 3 == 0 {
                Some(1)
            } else {
                Some(i % 4)
            }
        })
        .collect::<Vec<_>>();
    let model = table(false);
    let compact = model.to_f32()?;
    for max_depth in [None, Some(1)] {
        let cfg = Config {
            max_depth,
            ..config()
        };
        let mut forests = [
            model.search_forest(&roots, cfg, 3)?,
            compact.search_forest(&roots, cfg, 2)?,
        ];
        #[cfg(feature = "cuda")]
        let mut gpu = [
            model.cuda(0).search_forest(&roots, cfg)?,
            compact.cuda(0).search_forest(&roots, cfg)?,
        ];
        for (index, f) in forests.iter_mut().enumerate() {
            let original = f.columns().clone();
            for rules in [
                TreePolicy::new(Rule::Visits, Rule::Argmax),
                TreePolicy::new(Rule::GREEDY, Rule::Boltzmann(0.75)),
                TreePolicy::PREDICTED,
            ] {
                let full = expected(f, rules, &actions);
                let found = f.tree_estimates(rules, &actions, 3)?;
                check(&found, &full);
                if rules.root == Rule::Argmax {
                    assert!(
                        found
                            .iter()
                            .any(|q| q.probability == 0. && q.q.0 != [0.; 2])
                    );
                }
                #[cfg(feature = "cuda")]
                check(&gpu[index].tree_estimates(rules, &actions)?, &full);
                assert_eq!(f.columns(), &original, "precision {index}");
            }
        }
    }
    Ok(())
}

#[test]
fn estimates_reject_missing_evidence_and_wrong_coordinates_without_poisoning_the_tree()
-> Result<(), Error> {
    let source = completion::game();
    let roots = [1, 2, 31].map(|n| {
        let mut root = Root::new(0);
        root.budget = Some(n);
        root
    });
    let mut f = source.search_forest(&roots, config(), 2)?;
    let rules = TreePolicy::PREDICTED;
    let requests = [Some(0), None, Some(0)];
    let good = expected(&mut f, rules, &requests);
    let soft = arbolearn::root::PriorUpdate::new(0.).with_value(arbolearn::root::PriorValue::Soft);
    let invalid = TreePolicy::new(soft, rules.root);
    assert_eq!(
        f.tree_estimates::<ZeroSum>(invalid, &requests, 1),
        Err(Error::Config)
    );
    let priors = vec![1.; f.columns().visits.len()];
    assert_eq!(
        f.revalue_many::<ZeroSum, 1>([soft.into()], &priors, 1),
        Err(Error::Config)
    );
    assert_eq!(
        f.tree_estimates::<f64>(rules, &requests, 1),
        Err(Error::Dimensions)
    );
    assert_eq!(
        f.tree_estimates::<ZeroSum>(rules, &requests, 1),
        Err(Error::Root { row: 0 })
    );
    assert_eq!(
        f.tree_estimates::<GeneralSum<2>>(rules, &[], 1),
        Err(Error::Dimensions)
    );
    assert_eq!(
        f.tree_estimates::<GeneralSum<2>>(rules, &requests, 0),
        Err(Error::Config)
    );
    for action in [1, 3, usize::MAX] {
        let bad = [Some(0), Some(action), None];
        assert_eq!(
            f.tree_estimates::<GeneralSum<2>>(rules, &bad, 1),
            Err(Error::Root { row: 1 })
        );
    }
    check(&f.tree_estimates(rules, &requests, 1)?, &good);
    #[cfg(feature = "cuda")]
    {
        let mut device = source.cuda(0).search_forest(&roots, config())?;
        assert_eq!(
            device.tree_estimates::<ZeroSum>(invalid, &requests),
            Err(Error::Config)
        );
        assert_eq!(
            device.revalue_many::<ZeroSum, 1>([soft.into()], &priors),
            Err(Error::Config)
        );
        for bad in [1, 3, usize::MAX] {
            let slots = [None, Some(bad), Some(0)];
            assert_eq!(
                device.tree_estimates::<GeneralSum<2>>(rules, &slots),
                Err(Error::Root { row: 1 })
            );
        }
        check(&device.tree_estimates(rules, &requests)?, &good);
        joint::compare(
            &device.targets(rules.interior, rules.root)?,
            &f.targets(rules.interior, rules.root)?,
        );
    }
    Ok(())
}

#[test]
fn collection_keeps_visited_zeroes_drops_absent_slots_and_commits_one_stream() {
    use arbolearn::rl::{ActionEvaluator, ActionQuery, Discrete, Policy, planning::Play};
    use arbolearn::rng::Rng;

    let full = table(false);
    let narrow = full.to_f32().unwrap();
    let rules = TreePolicy::PREDICTED;
    let obs = Discrete::new(1usize, [3, 0, 1]);
    #[cfg(feature = "cuda")]
    let (gpu, compact) = (full.cuda(0), narrow.cuda(0));
    for max_depth in [Some(1), None] {
        for budget in [1, 48] {
            let cfg = Config {
                max_depth,
                budget,
                ..config()
            };
            let mut root = Root::new(1);
            root.exclude = vec![2];
            let mut search = full.search_forest(&[root], cfg, 1).unwrap();
            let target = search.targets(rules.interior, rules.root).unwrap();
            let original = search.columns();
            let supported: Vec<_> = original
                .visits
                .iter()
                .enumerate()
                .filter(|&(_, &n)| n > 0)
                .map(|(i, _)| (i, target.policy[i]))
                .collect();
            assert_eq!(supported.len(), if budget == 1 { 1 } else { 3 });
            let mut planners = [
                full.tree_planner::<GeneralSum<2>>(cfg, rules, 1),
                narrow.tree_planner::<GeneralSum<2>>(cfg, rules, 2),
                #[cfg(feature = "cuda")]
                gpu.tree_planner::<GeneralSum<2>>(cfg, rules),
                #[cfg(feature = "cuda")]
                compact.tree_planner::<GeneralSum<2>>(cfg, rules),
            ];
            for planner in &mut planners {
                for play in [Play::Mode, Play::Improved, Play::Recommended] {
                    planner.inner.play = play;
                    let mut rng = Rng::new(442);
                    let mut stream = rng.clone();
                    let step = planner.act(&obs, &mut rng).unwrap();
                    assert_eq!(step.info.policy, supported);
                    assert_eq!(step.info.value.unwrap().0.as_slice(), target.value);
                    assert_eq!(
                        Some(step.action),
                        play.choose(
                            usize::try_from(original.action[0]).ok(),
                            &step.info,
                            &mut stream
                        )
                    );
                    assert_eq!(rng, stream);
                }
                let queries = [None, Some(&supported[0].0)].map(|action| ActionQuery {
                    observation: &obs,
                    action,
                    seed: 442,
                });
                let estimates = planner.evaluate_actions(&queries).unwrap();
                assert_eq!(
                    Some(estimates[1].probability),
                    Selection::Sample.probability(supported.iter().map(|v| v.1), 0)
                );
                assert_eq!(estimates[1].value, estimates[0].value);
            }
        }
    }
}

#[test]
fn invalid_rows_are_ordered_by_search_then_support_then_projection() -> Result<(), Error> {
    let source = table(false);
    let rules = TreePolicy {
        root: Rule::Elite(2),
        ..TreePolicy::PREDICTED
    };
    for max_depth in [None, Some(1)] {
        let cfg = Config {
            max_depth,
            ..config()
        };
        let roots = [2, 1].map(|n| {
            let mut root = Root::new(1);
            root.budget = Some(n);
            root
        });
        let mut f = source.search_forest(&roots, cfg, 2)?;
        let counts = &f.columns().visits[..4];
        assert_eq!(counts.iter().filter(|&&v| v != 0).count(), 2);
        // Missing Q in row zero comes before insufficient elite support in row one.
        let requests = [counts.iter().position(|&v| v == 0), None];
        assert_eq!(
            f.tree_estimates::<GeneralSum<2>>(rules, &requests, 2),
            Err(Error::Root { row: 0 })
        );
        let invalid = [Root::new(0), Root::new(3)];
        let mut bad = source.search_forest(&invalid, cfg, 2)?;
        // A terminal root invalidates the batch before applying any new rule.
        assert_eq!(
            bad.targets(rules.interior, rules.root),
            Err(Error::Root { row: 1 })
        );
        #[cfg(feature = "cuda")]
        for (mut device, mut empty) in [
            (
                source.cuda(0).search_forest(&roots, cfg)?,
                source.cuda(0).search_forest(&invalid, cfg)?,
            ),
            (
                source.to_f32()?.cuda(0).search_forest(&roots, cfg)?,
                source.to_f32()?.cuda(0).search_forest(&invalid, cfg)?,
            ),
        ] {
            assert_eq!(
                device.tree_estimates::<GeneralSum<2>>(rules, &requests),
                Err(Error::Root { row: 0 })
            );
            assert_eq!(
                empty.targets(rules.interior, rules.root),
                Err(Error::Root { row: 1 })
            );
            let valid = TreePolicy::PREDICTED;
            let _ = device.tree_estimates::<GeneralSum<2>>(valid, &[None, None])?;
        }
    }
    Ok(())
}
