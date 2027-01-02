//! A stored root read must match a direct decision, including the
//! precision of completed Qs, the original recommendation and RNG use.

use super::*;
use arbolearn::{
    rl::{
        ActionEvaluator, ActionQuery, Discrete, Policy,
        planning::{Play, TreePlanner},
    },
    rng::Rng,
    root::{PriorUpdate, PriorValue, Target, TreePolicy},
    utility::GeneralSum,
};
use arbolearn_device::{ForestPlanner, Planner};

type U = GeneralSum<2>;

fn compare(
    mut direct: Planner<'_>,
    planner: TreePlanner<ForestPlanner<'_, U>>,
    target: Target,
    play: Play,
) -> Result<(), Error> {
    let mut trees = planner.with_tree_policy(target);
    trees.inner.play = play;
    direct.play = play;
    direct.target = target;
    let obs = Discrete::new(1, [3, 1, 2]);
    let seed = 811;
    let mut rng = Rng::new(seed);
    let mut other = rng.clone();
    let (baseline, cost) = direct.act_with_cost(&obs, &mut rng)?;
    let (decision, price) = trees.act_with_cost(&obs, &mut other)?;
    assert_eq!(
        (decision.action, price, other),
        (baseline.action, cost, rng)
    );
    let out = &baseline.info;
    let expected = out
        .improved
        .iter()
        .copied()
        .enumerate()
        .filter(|&(i, _)| match target {
            Target::Improved | Target::Recommended => i != 0,
            Target::Weighted(_) | Target::Prior(_) => out.visits[i] > 0,
        })
        .collect::<Vec<_>>();
    assert_eq!(decision.info.policy, expected);
    assert_eq!(decision.info.value.unwrap().0.as_slice(), out.policy_value);
    let mut actions = vec![None];
    for a in &obs.actions {
        if expected.iter().any(|&(i, _)| i == *a) {
            actions.push(Some(a));
        } else {
            let bad = [ActionQuery {
                observation: &obs,
                action: Some(a),
                seed,
            }];
            assert_eq!(
                trees.evaluate_actions(&bad).err(),
                Some(Error::Root { row: 0 })
            );
        }
    }
    let queries = actions
        .into_iter()
        .map(|action| ActionQuery {
            observation: &obs,
            action,
            seed,
        })
        .collect::<Vec<_>>();
    let got = trees.evaluate_action_costs(&queries)?;
    let want = ActionEvaluator::<_, usize, U>::evaluate_action_costs(&mut direct, &queries)?;
    for (query, estimate) in queries.iter().zip(got.estimates()) {
        if let Some(&a) = query.action {
            assert_eq!(
                Some(estimate.probability),
                decision
                    .info
                    .probability_of(arbolearn::root::Selection::Sample, |&slot| slot == a)
            );
        }
    }
    assert_eq!(
        got.into_rows().collect::<Vec<_>>(),
        want.into_rows().collect::<Vec<_>>()
    );
    let bad = [ActionQuery {
        observation: &obs,
        action: Some(&0),
        seed,
    }];
    assert_eq!(
        trees.evaluate_actions(&bad).err(),
        Some(Error::Root { row: 0 })
    );
    Ok(())
}

#[test]
fn original_roots_match_direct_execution_and_replay() -> Result<(), Error> {
    let table = table(false);
    let small = table.to_f32()?;
    let original = TreePolicy::PREDICTED;
    for (budget, play) in [
        (1, Play::Improved),
        (24, Play::Mode),
        (24, Play::Recommended),
    ] {
        let cfg = Config {
            budget,
            gumbel_scale: 0.3,
            ..config()
        };
        for t in [
            Target::Improved,
            Target::Recommended,
            Rule::Visits.into(),
            Rule::EpsilonGreedy(f64::from_bits(1)).into(),
            Rule::Boltzmann(3.).into(),
            PriorUpdate::new(1.).with_value(PriorValue::Transfer).into(),
            PriorUpdate::reverse_kl(0.25)
                .with_value(PriorValue::Soft)
                .into(),
        ] {
            compare(
                table.planner(cfg),
                table.tree_planner(cfg, original, 2),
                t,
                play,
            )?;
            compare(
                small.planner(cfg),
                small.tree_planner(cfg, original, 2),
                t,
                play,
            )?;
            #[cfg(feature = "cuda")]
            {
                let wide = table.cuda(0);
                let narrow = small.cuda(0);
                compare(wide.planner(cfg), wide.tree_planner(cfg, original), t, play)?;
                compare(
                    narrow.planner(cfg),
                    narrow.tree_planner(cfg, original),
                    t,
                    play,
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn every_reader_checks_exploration_only_when_sampling() -> Result<(), Error> {
    type Observation = Discrete<usize, usize>;
    fn check(
        mut planner: impl Policy<Observation, Action = usize, Error = Error>
        + ActionEvaluator<Observation, usize, U, Error = Error>,
    ) -> Result<(), Error> {
        let pair = Discrete::new(1, [0, 3]);
        let query = ActionQuery {
            observation: &pair,
            action: Some(&3),
            seed: 17,
        };
        // Slot 3 is visited, even though its exploration share rounded to zero.
        assert_eq!(planner.evaluate_actions(&[query])?[0].probability, 0.);
        let mut rng = Rng::new(17);
        assert_eq!(planner.act(&pair, &mut rng).err(), Some(Error::Config));
        assert_eq!(rng, Rng::new(17));
        assert_eq!(planner.act(&Discrete::new(1, [3]), &mut rng)?.action, 3);
        Ok(())
    }

    let table = table(false);
    let cfg = Config {
        gumbel_scale: 0.3,
        ..config()
    };
    let tiny = Rule::EpsilonGreedy(f64::from_bits(1));
    let mut direct = table.planner(cfg).with_rule(tiny);
    direct.play = Play::Improved;
    check(direct)?;
    let trees = || {
        let mut trees = table.tree_planner::<U>(cfg, TreePolicy::PREDICTED, 1);
        trees.inner.play = Play::Improved;
        trees
    };
    check(trees().with_tree_policy(Target::Weighted(tiny)))?;
    let rules = TreePolicy::new(Rule::Visits, tiny);
    check(trees().with_tree_policy(rules))?;
    let selector = arbolearn::search::TreeSelector::new([rules.interior], tiny, |e| e.values[0]);
    check(trees().with_tree_policy(selector))
}

#[test]
fn a_forced_decision_can_use_its_completion_but_cannot_claim_visits() -> Result<(), Error> {
    let table = table(false);
    let cfg = Config {
        search_single_action: false,
        ..config()
    };
    let obs = Discrete::new(0, [1]);
    for t in [
        Target::Improved,
        Target::Recommended,
        Rule::Visits.into(),
        PriorUpdate::new(0.).into(),
    ] {
        let mut rng = Rng::new(2);
        let mut trees = table
            .tree_planner::<U>(cfg, TreePolicy::PREDICTED, 1)
            .with_tree_policy(t);
        let row = trees.act(&obs, &mut rng);
        if matches!(t, Target::Improved | Target::Recommended) {
            let choice = row?;
            assert_eq!(choice.action, 1);
            assert_eq!(choice.info.value, Some(GeneralSum([0.; 2])));
        } else {
            assert!(row.is_err());
            assert_eq!(rng, Rng::new(2));
        }
    }
    Ok(())
}
