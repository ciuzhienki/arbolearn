//! Exercise both fixed-width backends with the same scorer as the game tree.

use super::*;
use arbolearn::{
    rl::{
        ActionEvaluator, ActionQuery, Discrete, Policy,
        planning::{Play, TreePlanner},
    },
    rng::Rng,
    root::{PriorUpdate, PriorValue, TreePolicy, TreeRule},
    search::TreeSelector,
    utility::GeneralSum,
};
use arbolearn_device::ForestPlanner;
type U = GeneralSum<2>;

fn rules() -> [TreeRule; 3] {
    let a = TreeRule::from(Rule::GREEDY);
    [a, a.with_trace_decay(0.), a]
}

#[test]
fn one_read_keeps_every_actor_count_and_visited_vector() -> Result<(), Error> {
    let roots: Vec<_> = (0..137)
        .map(|row| {
            let mut r = Root::new(row % 2);
            r.budget = Some(if row % 7 == 0 { 1 } else { 12 });
            if row % 4 == 3 {
                r.exclude = vec![0, 2];
            }
            r
        })
        .collect();
    let priors: Vec<_> = roots
        .iter()
        .flat_map(|r| {
            if r.state == 0 {
                [f64::NAN, 1., f64::NAN, -1.]
            } else {
                [0.125, 0.375, 0.125, 0.375]
            }
        })
        .collect();
    let model = table(false);
    let small = model.to_f32()?;
    for max_depth in [Some(1), None] {
        let cfg = Config {
            max_depth,
            ..config()
        };
        let mut reference = model.search_forest(&roots, cfg, 1)?;
        let mut other = small.search_forest(&roots, cfg, 3)?;
        let expected = reference.revalue_many::<U, 3>(rules(), &priors, 1)?;
        // Only the original estimates are accumulated in the forest's
        // own precision. These dyadic backed-up values agree exactly.
        let compact = other.revalue_many::<U, 3>(rules(), &priors, 3)?;
        assert_eq!(compact.len(), expected.len());
        for (i, (a, b)) in expected.iter().zip(&compact).enumerate() {
            let mut predicted = a.clone();
            for slot in &mut predicted.branches {
                let start = (4 * i + slot.action) * 2;
                slot.estimate = GeneralSum(
                    other.columns().qvalues[start..start + 2]
                        .try_into()
                        .unwrap(),
                );
            }
            assert_eq!(&predicted, b);
        }
        assert_eq!(expected.len(), roots.len());
        for (col, rule) in rules().into_iter().enumerate() {
            for p in [0, 1] {
                let data = reference.revalue(p, rule)?;
                for (i, r) in expected.iter().enumerate() {
                    assert_eq!(r.player as usize, i % 2);
                    assert_eq!(r.played as i64, reference.columns().action[i]);
                    let mask = &data.eligible[4 * i..4 * i + 4];
                    assert_eq!(r.branches.len(), mask.iter().filter(|e| **e).count());
                    for a in &r.branches {
                        let slot = 4 * i + a.action;
                        let x = a.evidence(r.player, Some(r.played)).unwrap();
                        assert_eq!(x.visits, u64::from(data.visits[slot]));
                        assert_eq!(x.prior, priors[slot]);
                        assert_eq!(x.played, a.action == r.played);
                        assert_eq!(a.estimate.0[p], reference.columns().qvalues[2 * slot + p]);
                        assert_eq!(a.values[col].0[p], data.scores[slot]);
                    }
                }
            }
        }
        assert_eq!(
            other.revalue_many::<U, 0>([], &priors, 1),
            Err(Error::Dimensions)
        );
        assert_eq!(
            other.revalue_many::<U, 3>(rules(), &priors[1..], 1),
            Err(Error::Dimensions)
        );
        assert_eq!(
            other.revalue_many::<f64, 3>(rules(), &priors, 1),
            Err(Error::Dimensions)
        );
        assert_eq!(
            other.revalue_many::<U, 3>(rules(), &priors, 0),
            Err(Error::Config)
        );
        let mut bad = priors.clone();
        bad[1] = f64::INFINITY;
        assert_eq!(
            other.revalue_many::<U, 3>(rules(), &bad, 1),
            Err(Error::Root { row: 0 })
        );
        #[cfg(feature = "cuda")]
        for (mut gpu, expected) in [
            (model.cuda(0).search_forest(&roots, cfg)?, expected),
            (small.cuda(0).search_forest(&roots, cfg)?, compact),
        ] {
            let gpu_rows = gpu.revalue_many(rules(), &priors)?;
            assert_eq!(expected, gpu_rows);
            assert_eq!(
                gpu.revalue_many::<U, 3>(rules(), &bad),
                Err(Error::Root { row: 0 })
            );
            assert_eq!(gpu.revalue_many(rules(), &priors)?, expected);
        }
    }
    Ok(())
}

fn check(planner: TreePlanner<ForestPlanner<'_, U>>, relative: bool) -> Result<(), Error> {
    let rule = PriorUpdate::new(0.7).with_value(PriorValue::Transfer);
    // The second actor deliberately picks low values. All Q coordinates
    // and the transfer must still use the original players and returns.
    let reader = TreeSelector::new(rules(), rule, |x| -x.values[0]);
    // Column offsets never change the ordering here. Exercise both
    // scoring paths with the same replay and transfer assertions.
    let reader = if relative {
        reader.relative_to_best()
    } else {
        reader
    };
    let mut planner = planner.with_tree_policy(reader);
    planner.inner.play = Play::Mode;
    let obs = Discrete::new(1, [2, 3, 1]);
    let choices = [Some(&1), Some(&2), Some(&3), None];
    let queries = choices.map(|action| ActionQuery {
        observation: &obs,
        action,
        seed: 82,
    });
    let mut stream = Rng::new(82);
    let (decision, cost) = planner.act_with_cost(&obs, &mut stream)?;
    let mut reference = Rng::new(82);
    reference.next_u64();
    assert_eq!(stream, reference);
    assert_eq!(decision.action, 3);
    assert!(cost.is_transfer() && cost.units().0 > 0.);
    assert_eq!(cost.actor(), Some(1));
    let mut mean = [0.; 2];
    let estimates = planner.evaluate_action_costs(&queries)?;
    let mut mass = 0.;
    for ((x, price), a) in estimates.into_rows().zip(choices) {
        assert_eq!(cost, price);
        assert_eq!(decision.info.value, Some(x.value));
        if let Some(&a) = a {
            assert_eq!(x.q.0, RETURNS[a]);
            assert_eq!(
                Some(x.probability),
                decision
                    .info
                    .probability_of(arbolearn::root::Selection::Sample, |&slot| slot == a)
            );
            mass += x.probability;
            let weight = decision.info.policy.iter().find(|v| v.0 == a).unwrap().1;
            for (m, v) in mean.iter_mut().zip(x.q.0) {
                *m += weight * v;
            }
        }
    }
    assert!((mass - 1.).abs() < 1e-12);
    let expected = cost.apply(GeneralSum(mean)).unwrap().0;
    for (v, w) in expected.into_iter().zip(decision.info.value.unwrap().0) {
        assert!((v - w).abs() < 1e-12)
    }
    // Failure before collection must not draw from the caller's stream.
    let mut invalid =
        planner.with_tree_policy(TreeSelector::new(rules(), Rule::GREEDY, |_| f64::NAN));
    assert_eq!(
        invalid.act(&obs, &mut stream).err(),
        Some(Error::Numerical { row: 0 })
    );
    assert_eq!(stream, reference);
    let mut empty = invalid.with_tree_policy(TreeSelector::new([], Rule::GREEDY, |_| 0.));
    assert_eq!(empty.act(&obs, &mut stream).err(), Some(Error::Config));
    assert_eq!(stream, reference);
    Ok(())
}

#[test]
fn a_custom_selector_prices_and_replays_the_same_action() -> Result<(), Error> {
    let model = table(false);
    let small = model.to_f32()?;
    for max_depth in [None, Some(1)] {
        let cfg = Config {
            rule: Config::default().rule,
            gumbel_scale: 0.2,
            max_depth,
            ..config()
        };
        for relative in [false, true] {
            check(model.tree_planner(cfg, TreePolicy::PREDICTED, 2), relative)?;
            check(small.tree_planner(cfg, TreePolicy::PREDICTED, 2), relative)?;
            #[cfg(feature = "cuda")]
            {
                check(
                    model.cuda(0).tree_planner(cfg, TreePolicy::PREDICTED),
                    relative,
                )?;
                check(
                    small.cuda(0).tree_planner(cfg, TreePolicy::PREDICTED),
                    relative,
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn profile_reads_match_each_players_rule_on_mixed_depth_forests() -> Result<(), Error> {
    use arbolearn::root::{ChanceBackup, TreeProfile};
    let deep = TreeRule::from(Rule::GREEDY);
    let direct = deep.with_trace_decay(0.);
    let profile = TreeProfile::new(deep, direct);
    let profiles = [profile, TreeProfile::new(direct, deep), profile];
    let bad = TreeProfile::new(
        deep,
        TreeRule {
            chance: ChanceBackup::Predicted,
            ..direct
        },
    );
    let roots = (0..69)
        .map(|i| {
            let mut root = Root::new(0);
            root.budget = Some(if i % 3 == 0 { 1 } else { 48 });
            root
        })
        .collect::<Vec<_>>();
    let priors = [0., 1., 0., 0.].repeat(roots.len());
    for (chance, actor) in [(false, 0), (false, 1), (true, 0)] {
        // The first successor is a decision for player one or a chance
        // outcome. Actor one therefore has an extra turn in the second case.
        let model = table_with_actor(chance, actor);
        let small = model.to_f32()?;
        let expected_rules = if actor == 1 {
            [deep, direct, deep]
        } else {
            [direct, deep, direct]
        };
        let mut full = model.search_forest(&roots, config(), 2)?;
        let mut compact = small.search_forest(&roots, config(), 3)?;
        for f in [&mut full, &mut compact] {
            let expected = f.revalue_many::<U, 3>(expected_rules, &priors, 1)?;
            assert_eq!(
                f.revalue_profiles::<U, 1>([bad], &priors, 2),
                Err(Error::Config)
            );
            assert_eq!(f.revalue_profiles(profiles, &priors, 2)?, expected);
            let [a, b, c] = expected[1].branches[0].values;
            assert_eq!(a, c);
            assert_eq!(a == b, chance);
        }
        #[cfg(feature = "cuda")]
        for (mut device, mut host) in [
            (model.cuda(0).search_forest(&roots, config())?, full),
            (small.cuda(0).search_forest(&roots, config())?, compact),
        ] {
            let expected = host.revalue_profiles::<U, 3>(profiles, &priors, 1)?;
            assert_eq!(
                device.revalue_profiles::<U, 1>([bad], &priors),
                Err(Error::Config)
            );
            assert_eq!(device.revalue_profiles(profiles, &priors)?, expected);
        }
    }
    Ok(())
}

#[path = "ranked/mixed.rs"]
mod mixed;
