mod _centered;
mod _components;
mod _iteration;
mod _plan;
mod _priority;
use super::*;
use crate::rl::control::ActionPrior;
use crate::rl::{Env, Policy, mdp::Branch};
use crate::rng::Rng;
use crate::root::{PriorUpdate, PriorValue, TrainingTargets};

fn cycle() -> Mdp {
    let a = Branch::new(0.25, 0, 2.);
    let mut b = Branch::new(0.75, 1, -1.);
    b.discount = 0.5;
    Mdp::new(
        0,
        vec![
            vec![vec![a, b], vec![], vec![Branch::new(1., 2, 0.3)]],
            vec![
                vec![],
                vec![Branch::new(1., 0, 0.5)],
                vec![Branch::new(1., 2, 0.6)],
            ],
            vec![vec![], vec![], vec![]],
        ],
    )
    .unwrap()
}

fn expand(
    model: &Mdp,
    state: usize,
    depth: usize,
    rule: impl Into<BranchRule> + Copy,
    leaf: &[f64],
) -> TrainingTargets<usize> {
    let actions = model.legal(state).unwrap();
    assert!(!actions.is_empty() && depth > 0);
    let branches = actions.iter().map(|&a| {
        let expected: f64 = model
            .outcomes(state, a)
            .unwrap()
            .iter()
            .map(|b| {
                let v = if model.legal(b.next).unwrap().is_empty() {
                    0.
                } else if depth == 1 {
                    leaf[b.next]
                } else {
                    expand(model, b.next, depth - 1, rule, leaf).value.unwrap()
                };
                b.probability * (0.9 * b.discount).mul_add(v, b.reward)
            })
            .sum();
        crate::root::Branch::new(a, expected)
    });
    match rule.into() {
        BranchRule::Weighted(r) => r.targets(0, branches),
        BranchRule::Prior(update) => {
            let view = View::new(state, actions);
            let weights: Vec<_> = actions.iter().map(|a| weight(&view, a)).collect();
            crate::root::prior_targets(0, branches, &weights, update)
        }
    }
    .unwrap()
}

fn weight(view: &View, action: &usize) -> f64 {
    assert!(view.actions.contains(action));
    (view.state + 1 + 2 * action) as f64
}

#[test]
fn cyclic_chance_model_matches_full_enumeration_at_every_depth() {
    let model = cycle();
    let leaf = [-4., 7., f64::NAN];
    for rule in [
        Rule::Visits,
        Rule::GREEDY,
        Rule::Argmax,
        Rule::EpsilonGreedy(0.2),
        Rule::Elite(1),
        Rule::Elite(2),
        Rule::Boltzmann(0.5),
    ] {
        let layers = model.countdown(0.9, 6, rule, Some(&leaf)).unwrap();
        assert_eq!(layers.len(), 6);
        for (i, layer) in layers.into_iter().enumerate() {
            let rolling = model.lookahead(0.9, i + 1, rule, Some(&leaf)).unwrap();
            assert_eq!(rolling.source.continuation(), layer.source.continuation());
            assert_eq!(layer.source.continuation()[2], 0.);
            for state in 0..2 {
                let expected = expand(&model, state, i + 1, rule, &leaf);
                let row = layer.source.at(state).unwrap();
                let got = row.targets_with(rule).unwrap();
                assert_eq!(got, expected);
                for (a, q) in row.values {
                    assert_eq!(
                        q,
                        model
                            .action_value(state, a, 0.9, layer.source.continuation())
                            .unwrap()
                    );
                }
            }
        }
    }
}

#[test]
fn exact_but_rolling_can_miss_the_deadline() {
    // Cash out now or move to a prize that is always one step farther away.
    let branch = |s, r| vec![Branch::new(1., s, r)];
    let mut mdp = Mdp::new(
        0,
        vec![
            vec![branch(3, 1.), branch(1, 0.)],
            vec![branch(3, 2.), branch(2, 0.)],
            vec![branch(3, 3.), vec![]],
            vec![vec![], vec![]],
        ],
    )
    .unwrap();
    let mut rng = Rng::new(22);
    let mut running = mdp.lookahead(1., 2, Rule::GREEDY, None).unwrap();
    let obs = mdp.reset(&mut rng).unwrap();
    let planned = running.act(&obs, &mut rng).unwrap();
    assert_eq!(planned.info.value, Some(2.));
    let next = mdp.step(&planned.action, &mut rng).unwrap();
    assert_eq!(next.reward, 0.);
    let later = running.act(&next.observation, &mut rng).unwrap();
    assert_eq!(later.action, 1);
    assert_eq!(mdp.step(&later.action, &mut rng).unwrap().reward, 0.);
    let mut layers = mdp.countdown(1., 2, Rule::GREEDY, None).unwrap();
    let mut obs = mdp.reset(&mut rng).unwrap();
    let mut reward = 0.;
    while let Some(mut policy) = layers.pop() {
        let action = policy.act(&obs, &mut rng).unwrap().action;
        let next = mdp.step(&action, &mut rng).unwrap();
        reward += next.reward;
        obs = next.observation;
    }
    assert_eq!(reward, 2.);
}

#[test]
fn sparse_lookahead_menus_preserve_the_requested_order() {
    let mdp = cycle();
    let mut scorer = mdp.lookahead(0.5, 2, Rule::GREEDY, None).unwrap().source;
    let full = View::new(0, mdp.legal(0).unwrap());
    let reverse = View::new(0, [2, 0]);
    let expected = scorer.at(0).unwrap();
    let mut reversed = expected.clone();
    reversed.values.reverse();
    assert_eq!(
        scorer.scores(&[&full, &reverse]).unwrap(),
        [expected, reversed]
    );
    for invalid in [View::new(2, []), View::new(0, [0, 0]), View::new(0, [0, 1])] {
        assert_eq!(scorer.scores(&[&invalid]), Err(Error::Action));
    }
}

#[test]
fn legal_subset_cutoffs_and_malformed_settings() {
    let mdp = cycle();
    let make = |g, d, r, v| mdp.lookahead(g, d, r, v);
    assert_eq!(
        make(-1., 1, Rule::GREEDY, None).unwrap_err(),
        Error::Iteration
    );
    assert_eq!(
        make(0., 0, Rule::GREEDY, None).unwrap_err(),
        Error::Iteration
    );
    assert_eq!(
        make(1., 1, Rule::Elite(3), None).unwrap_err(),
        Error::Policy { state: 0 }
    );
    assert_eq!(
        make(1., 1, Rule::GREEDY, Some(&[2.])).unwrap_err(),
        Error::Shape
    );
    assert_eq!(
        make(1., 1, Rule::GREEDY, Some(&[0., f64::NAN, 0.])).unwrap_err(),
        Error::NonFinite
    );
    let mut plan = make(0., 1000, Rule::Visits, None).unwrap();
    assert_eq!(plan.source.at(2).unwrap_err(), Error::Action);
    let row = plan.targets(&[&View::new(0, [2])]).unwrap();
    assert_eq!(row[0].policy, [(2, 1.)]);
    assert_eq!(row[0].value, Some(0.3));
    for actions in [vec![2, 2], vec![1], vec![]] {
        assert!(plan.targets(&[&View::new(0, actions)]).is_err());
    }
    assert_eq!(mdp.countdown(0., 8, Rule::GREEDY, None).unwrap().len(), 8);
}

#[cfg(feature = "search")]
#[test]
fn first_visits_to_a_finite_tree_match_every_rule_on_the_same_leaf_values() {
    use crate::rl::planning::{FiniteModel, OneStep};
    let mdp = cycle();
    let a = View::new(0, [2, 0]);
    let b = View::new(1, [1, 2]);
    let masked = View::new(0, [0]);
    let observations = [&a, &b, &masked];
    let mut model = FiniteModel::new(&mdp, 0.92, None).unwrap();
    for r in [
        Rule::Visits,
        Rule::GREEDY,
        Rule::Boltzmann(1.),
        Rule::Argmax,
        Rule::Elite(1),
        Rule::EpsilonGreedy(0.3),
    ] {
        let mut plan = mdp.lookahead(0.92, 8, r, None).unwrap();
        model.update_values(plan.source.continuation()).unwrap();
        let expected = plan.targets(&observations).unwrap();
        let mut compiled = ValuePolicy::new(&model, r);
        assert_eq!(compiled.targets(&observations).unwrap(), expected);
        let mut teacher = ValuePolicy::new(OneStep::new(&mut model).with_batch_limit(2), r);
        assert_eq!(teacher.targets(&observations).unwrap(), expected);
    }
}

#[test]
fn prior_sweeps_match_regularized_chance_tree_with_action_gaps() {
    let model = cycle();
    let leaf = [-4., 7., f64::NAN];
    for update in [
        PriorUpdate::new(0.),
        PriorUpdate::new(2.),
        PriorUpdate::new(2.).with_value(PriorValue::Soft),
        PriorUpdate::new(50.)
            .with_value(PriorValue::Soft)
            .with_max_kl(0.03),
        PriorUpdate::new(3.)
            .with_value(PriorValue::Soft)
            .with_max_kl(0.),
    ] {
        let rule = ActionPrior::new(update, weight);
        let layers = model.countdown(0.9, 5, rule, Some(&leaf)).unwrap();
        for (i, mut policy) in layers.into_iter().enumerate() {
            let rolling = model.lookahead(0.9, i + 1, rule, Some(&leaf)).unwrap();
            assert_eq!(rolling.source.continuation(), policy.source.continuation());
            for state in 0..2 {
                let view = View::new(state, model.legal(state).unwrap());
                let got = policy.targets(&[&view]).unwrap().remove(0);
                let expected = expand(&model, state, i + 1, update, &leaf);
                assert_eq!(got, expected);
            }
        }
    }
}

#[test]
fn invalid_prior_is_rejected_at_its_live_state_even_for_one_step() {
    let model = cycle();
    for bad in [-1., 0., f64::NAN, f64::INFINITY] {
        let rule = ActionPrior::new(
            PriorUpdate::new(1.),
            move |view: &View, _: &usize| {
                if view.state == 1 { bad } else { 1. }
            },
        );
        assert!(matches!(
            model.lookahead(1., 1, rule, None),
            Err(Error::Policy { state: 1 })
        ));
    }
    let transfer = PriorUpdate::new(1.).with_value(PriorValue::Transfer);
    assert!(matches!(
        model.iterate(0.5, 0., 1, transfer),
        Err(Error::Policy { state: 0 })
    ));
}
