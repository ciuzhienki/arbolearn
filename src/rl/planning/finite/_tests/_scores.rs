//! Compare the stored graph with inference and exact one-layer backups.

use super::*;
use crate::rl::{
    ActionEvaluator, ActionQuery,
    control::{Scorer, ValuePolicy},
    planning::OneStep,
};
use crate::root::{PriorUpdate, PriorValue};

#[test]
fn chance_scores_and_replay_costs_follow_the_current_critic() {
    let mdp = task();
    let root = Discrete::new(0, [2, 0]);
    let masked = Discrete::new(0, [0]);
    let queries =
        [(&root, Some(&2)), (&root, Some(&0)), (&masked, None)].map(|(observation, action)| {
            ActionQuery {
                seed: 4,
                observation,
                action,
            }
        });
    let rule = PriorUpdate::new(0.75).with_value(PriorValue::Soft);
    // Search priors can exclude the optimal move. A scorer supplies Q for
    // every observed move and leaves the policy to the caller.
    let graph =
        FiniteModel::with_policy(&mdp, 0.5, &[8., 0.], &[vec![0., 0., 1.], vec![0.; 3]]).unwrap();
    let centered = graph.clone().center_chance().unwrap();
    assert_ne!(graph.nodes()[2].edges, centered.nodes()[2].edges);
    for mut model in [graph, centered] {
        for values in [[4., 0.], [-8., 123.], [13., f64::MAX]] {
            model.update_values(&values).unwrap();
            let mut exact = mdp.lookahead(0.5, 1, rule, Some(&values)).unwrap();
            let expected = exact.evaluate_action_costs(&queries).unwrap();
            let mut direct = ValuePolicy::new(&model, rule);
            assert_eq!(direct.evaluate_action_costs(&queries).unwrap(), expected);
            let mut step = ValuePolicy::new(OneStep::new(&mut model), rule);
            assert_eq!(step.evaluate_action_costs(&queries).unwrap(), expected);
        }
    }
}

#[test]
fn borrowed_graph_matches_owned_search_and_one_step_on_both_kinds_of_edges() {
    use crate::rl::planning::PlanError;

    let deterministic = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(1., 0, 1.)],
                vec![],
                vec![Branch::new(1., 1, 2.)],
            ],
            vec![vec![]; 3],
        ],
    )
    .unwrap();
    let root = Discrete::new(0, [2, 0]);
    let masked = Discrete::new(0, [0]);
    let starts = [(7, &root), (u64::MAX, &masked), (8, &root)];
    for mdp in [deterministic, task()] {
        let model = FiniteModel::new(&mdp, 0.5, Some(&[4., 0.])).unwrap();
        let mut shared = Planner::new(&model, 16).with_batch_limit(1);
        let mut owned = Planner::new(model.clone(), 16);
        let observations = [&root, &masked];
        assert_eq!(
            shared.one_step().values(&observations).unwrap(),
            (&model).scores(&observations).unwrap()
        );
        assert_eq!(
            reanalyze(&mut shared.recurrent(), starts).unwrap(),
            reanalyze(&mut owned.recurrent(), starts).unwrap()
        );
        let invalid = Discrete::new(usize::MAX, [0]);
        assert_eq!(shared.one_step().values(&[&invalid]), Err(PlanError::Model));
        assert_eq!(owned.one_step().values(&[&invalid]), Err(PlanError::Model));
    }
}

#[test]
fn compiled_scores_reject_non_decisions_and_invalid_masks() {
    let mut model = FiniteModel::new(&task(), 0.5, None).unwrap();
    assert!(model.scores(&[]).unwrap().is_empty());
    let root = Discrete::new(0, [0, 2]);
    for obs in [
        Discrete::new(0, []),
        Discrete::new(0, [0, 0]),
        Discrete::new(0, [1]),
        Discrete::new(1, [0]), // terminal
        Discrete::new(2, [0]), // valid chance outcome, not a decision
        Discrete::new(usize::MAX, [0]),
    ] {
        assert_eq!(model.scores(&[&root, &obs]), Err(Error::State(obs.state)));
        assert!(OneStep::new(&mut model).values(&[&root, &obs]).is_err());
    }
    let scores = model.scores(&[&root]).unwrap();
    assert_eq!(scores, OneStep::new(&mut model).values(&[&root]).unwrap());
}

#[test]
fn only_requested_actions_must_have_representable_backups() {
    let task = Mdp::new(
        0,
        vec![vec![
            vec![Branch::new(1., 0, f64::MAX)],
            vec![Branch::new(1., 0, -f64::MAX)],
        ]],
    )
    .unwrap();
    let mut model = FiniteModel::new(&task, 1., Some(&[f64::MAX])).unwrap();
    let safe = Discrete::new(0, [1]);
    let full = Discrete::new(0, [0, 1]);
    assert_eq!(model.scores(&[&safe]).unwrap()[0].values, [(1, 0.)]);
    assert_eq!(model.scores(&[&full]), Err(Error::State(0)));
    assert!(OneStep::new(&mut model).values(&[&full]).is_err());
}
