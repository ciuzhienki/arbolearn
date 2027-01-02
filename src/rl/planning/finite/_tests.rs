mod _scores;

use super::*;
use crate::rl::planning::Planner;
use crate::rl::{Policy, Runner, reanalyze};
use crate::rng::Rng;
use crate::search::Noise;

fn task() -> Mdp {
    let mut back = Branch::new(0.25, 0, 1.0);
    back.discount = 0.5;
    Mdp::new(
        0,
        vec![
            vec![
                vec![back, Branch::new(0.75, 1, 2.0)],
                vec![],
                vec![Branch::new(1.0, 1, -1.0)],
            ],
            vec![vec![]; 3],
        ],
    )
    .unwrap()
}

#[test]
fn chance_afterstates_pay_each_reward_and_discount_exactly_once() {
    let model = FiniteModel::new(&task(), 0.5, Some(&[4.0, 1024.0])).unwrap();
    assert_eq!((model.nodes().len(), model.width()), (3, 3));
    assert_eq!(
        model.nodes()[0].edges[0],
        Edge {
            action: 0,
            prior: 1.0,
            next: 2,
            reward: 0.0,
            discount: 1.0
        }
    );
    assert_eq!(model.nodes()[1].value, 0.0);
    let chance = &model.nodes()[2];
    assert!(chance.chance);
    assert_eq!(chance.value, 2.0);
    assert_eq!(
        chance.edges[0],
        Edge {
            action: 0,
            prior: 0.25,
            next: 0,
            reward: 1.0,
            discount: 0.25
        }
    );
    let mut planner = Planner::new(model, 32);
    planner.spec.noise = Noise::Zero;
    let mut runner = Runner::new(task(), 73);
    let first = runner.step(&mut planner.recurrent()).unwrap();
    assert_eq!(first.action, 0);
    assert_eq!(runner.elapsed(), 1);
    assert!(first.info.value.unwrap() > 1.0);
    let mut other = planner.clone();
    other.spec.exclude.push(0);
    let label = reanalyze(&mut other.recurrent(), [(0, &first.observation)]).unwrap();
    assert_eq!(label[0].action, 2);
    assert_eq!(first.action, 0);
    assert_eq!(runner.elapsed(), 1);
    for state in [1, 2, 3] {
        assert!(
            planner
                .recurrent()
                .act(&Discrete::new(state, [0, 2]), &mut Rng::new(0))
                .is_err()
        );
    }
}

#[test]
fn priors_keep_their_ratios_when_narrowed_and_respect_unavailable_slots() {
    let mdp = task();
    for peak in [0.0, 1e-300, 1.0, f64::MAX] {
        let policy = [vec![peak / 2.0, 0.0, peak], vec![0.0; 3]];
        let model = FiniteModel::with_policy(&mdp, 1.0, &[0.0; 2], &policy).unwrap();
        let mut planner = Planner::new(model, 0);
        planner.spec.noise = Noise::Zero;
        let label = planner
            .recurrent()
            .act(&Discrete::new(0, [2, 0]), &mut Rng::new(11))
            .unwrap();
        assert_eq!(label.info.policy.len(), 2);
        let expected = if peak > 0.0 { 2.0 / 3.0 } else { 0.5 };
        let actual = label.info.policy.iter().find(|(a, _)| *a == 2).unwrap().1;
        assert!((actual - expected).abs() < 1e-6);
    }
}

#[test]
fn malformed_estimates_are_rejected_before_model_use() {
    let mdp = task();
    assert_eq!(
        FiniteModel::new(&mdp, f64::NAN, None).unwrap_err(),
        Error::Discount
    );
    for v in [vec![1.0], vec![1.0, f64::INFINITY]] {
        assert_eq!(
            FiniteModel::new(&mdp, 1.0, Some(&v)).unwrap_err(),
            Error::Dimensions
        );
    }
    let build = |rows: &[Vec<f64>]| FiniteModel::with_policy(&mdp, 1.0, &[0.0; 2], rows);
    assert_eq!(build(&[]).unwrap_err(), Error::Dimensions);
    for row in [
        vec![0.0],
        vec![0.0, 1.0, 0.0],
        vec![-1.0, 0.0, 0.0],
        vec![0.0, 0.0, f64::NAN],
    ] {
        assert_eq!(build(&[row, vec![0.0; 3]]).unwrap_err(), Error::State(0));
    }
    let overflow = Mdp::new(0, vec![vec![vec![Branch::new(0.5, 0, f64::MAX); 2]]]).unwrap();
    assert_eq!(
        FiniteModel::new(&overflow, 1.0, Some(&[f64::MAX])).unwrap_err(),
        Error::State(0)
    );
}

#[test]
fn one_bellman_sweep_matches_fresh_edges_with_and_without_chance() {
    use crate::model::{self, ModelSearch};
    use crate::rl::planning::OneStep;
    use crate::search::Spec;
    let task = task();
    let obs = Discrete::new(0, [2, 0]);
    for gamma in [0., 0.5, 1.] {
        for x in [-20., 0., 4.] {
            let values = [x, 1024.];
            let mut model = FiniteModel::new(&task, gamma, Some(&values)).unwrap();
            let lookahead = OneStep::new(&mut model).values(&[&obs]).unwrap().remove(0);
            let mut roots = Vec::new();
            model.initial(&[&obs], &mut roots);
            let mut tree = ModelSearch::new(&roots[0], Default::default()).unwrap();
            let mut spec = Spec::halving(2);
            spec.noise = Noise::Zero;
            tree.begin(spec).unwrap();
            model::single(&mut tree, &mut model, 1, || false).unwrap();
            for &(action, q) in &lookahead.values {
                let edge = tree.outcome().root_node().edge(action).unwrap();
                assert_eq!(edge.visits, 1);
                assert_eq!(edge.value(), Some(q));
                assert_eq!(task.action_value(0, action, gamma, &values), Ok(q));
            }
        }
    }
}

#[test]
fn expected_priors_match_one_step_probabilities_without_changing_outcomes() {
    use crate::rl::{control::Boltzmann, planning::OneStep};
    let mdp = task();
    let estimates = [4., 1024.];
    let mut model = FiniteModel::new(&mdp, 0.5, Some(&estimates)).unwrap();
    let rule = Boltzmann::new(0.75).unwrap();
    let guided = FiniteModel::with_lookahead(&mdp, 0.5, &estimates, rule).unwrap();
    assert_eq!(model.nodes()[1..], guided.nodes()[1..]);
    let root = Discrete::new(0, [0, 2]);
    let values = OneStep::new(&mut model).values(&[&root]).unwrap();
    let probabilities = values[0].probabilities(rule).unwrap();
    let edges = &guided.nodes()[0].edges;
    assert_eq!(
        edges.iter().map(|e| e.prior).collect::<Vec<_>>(),
        probabilities
    );
    assert!(probabilities[0] > probabilities[1]);
    assert_eq!(guided.nodes()[0].value, estimates[0]);
    let mdp = Mdp::new(0, vec![vec![vec![Branch::new(1., 0, f64::MAX)]]]).unwrap();
    assert_eq!(
        FiniteModel::with_lookahead(&mdp, 1., &[f64::MAX], rule).unwrap_err(),
        Error::State(0)
    );
}

#[test]
fn centering_preserves_the_expectation_for_other_continuations() {
    let mdp = task();
    let model = FiniteModel::new(&mdp, 0.5, Some(&[8., 0.])).unwrap();
    let centered = model.clone().center_chance().unwrap();
    assert_eq!(&model.nodes()[..2], &centered.nodes()[..2]);
    assert_eq!(
        centered.nodes(),
        centered.clone().center_chance().unwrap().nodes()
    );
    let node = &centered.nodes()[2];
    assert_ne!(node.edges[0].reward, model.nodes()[2].edges[0].reward);
    for e in &node.edges {
        assert_eq!(
            e.reward + e.discount * centered.nodes()[e.next].value,
            node.value
        );
    }
    for x in [-12., 0., 4., 17.] {
        let actual: f64 = node
            .edges
            .iter()
            .map(|e| e.prior * (e.reward + e.discount * [x, 0.][e.next]))
            .sum();
        assert!((actual - mdp.action_value(0, 0, 0.5, &[x, 0.]).unwrap()).abs() < 1e-12);
    }
    let extreme = Mdp::new(
        0,
        vec![
            vec![vec![
                Branch::new(0.25, 0, f64::MAX),
                Branch::new(0.75, 1, f64::MAX),
            ]],
            vec![vec![]],
        ],
    )
    .unwrap();
    let f = FiniteModel::new(&extreme, 1., Some(&[-f64::MAX, 0.])).unwrap();
    assert_eq!(f.center_chance().unwrap_err(), Error::State(2));
}

#[test]
fn a_finite_reference_uses_the_same_actions_and_outcome_indices() {
    let mdp = task();
    let exact = mdp.value_iteration(0.5, 1e-14, 100).unwrap();
    let reference = FiniteModel::new(&mdp, 0.5, Some(&exact.values)).unwrap();
    let obs = Discrete::new(0, [0, 2]);
    for steps in [2, 4, 32, 128] {
        let mut planner = Planner::new(FiniteModel::new(&mdp, 0.5, None).unwrap(), steps);
        planner.spec.noise = Noise::Zero;
        planner
            .recurrent()
            .inspect([(42, &obs)], |_, out| {
                assert_eq!(
                    reference.explain(99, &out),
                    Err(ExplainError::Reference(Error::State(99)))
                );
                assert_eq!(
                    reference.explain(1, &out),
                    Err(ExplainError::Reference(Error::State(1)))
                );
                let rows = reference.explain(0, &out).unwrap();
                assert_eq!(rows.len(), 2);
                for row in rows {
                    let expected = mdp.action_value(0, row.action, 0.5, &exact.values).unwrap();
                    assert!((row.reference - expected).abs() < 1e-12);
                    assert!(row.max_residual < 1e-12);
                    assert!(row.choices <= 1e-12);
                }
            })
            .unwrap();
    }
}

#[test]
fn a_full_model_tree_recovers_the_same_bellman_sweeps_as_the_finite_model() {
    use crate::root::Rule;
    use crate::search::Interior;
    use std::num::NonZeroU32;

    // Every action passes through an afterstate. Four model edges represent two real decisions, including on the self-loops.
    let task = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(0.25, 0, 1.), Branch::new(0.75, 1, -1.)],
                vec![Branch::new(0.75, 0, 0.5), Branch::new(0.25, 1, 0.25)],
            ],
            vec![
                vec![Branch::new(0.25, 0, -0.75), Branch::new(0.75, 1, 1.5)],
                vec![Branch::new(0.5, 0, 0.25), Branch::new(0.5, 1, 0.)],
            ],
        ],
    )
    .unwrap();
    let leaf = [1.25, -0.75];
    let model = FiniteModel::new(&task, 0.8, Some(&leaf)).unwrap();
    let mut planner = Planner::new(model, 1024);
    planner.spec.noise = Noise::Zero;
    planner.config.interior = Interior::Uct { c: 100. };
    let roots = [Discrete::new(0, [0, 1]), Discrete::new(1, [1, 0])];
    let mut planner = planner
        .recurrent()
        .with_horizon(NonZeroU32::new(4).unwrap());
    planner
        .inspect(roots.iter().map(|obs| (0, obs)), |obs, tree| {
            assert_eq!(tree.node_count(), 31);
            for rule in [
                Rule::GREEDY,
                Rule::EpsilonGreedy(0.4),
                Rule::Boltzmann(0.75),
                Rule::Elite(2),
            ] {
                let values = tree.revalue(rule).unwrap();
                let full = task.lookahead(0.8, 2, rule, Some(&leaf)).unwrap();
                let row = full.source.at(obs.state).unwrap();
                for b in &values {
                    assert!((row.values[b.action].1 - b.value).abs() < 1e-12);
                }
                let targets = rule.targets(0, values).unwrap();
                let reference = row.targets_with(rule).unwrap();
                assert!((targets.value.unwrap() - reference.value.unwrap()).abs() < 1e-12);
            }
        })
        .unwrap();
}

#[test]
fn refreshing_a_critic_matches_recompiling_only_the_estimates() {
    let mdp = task();
    let priors = [vec![4., 0., 9.], vec![0.; 3]];
    for gamma in [0., 0.37, 0.999, 1.] {
        let build = |v: &[f64]| FiniteModel::with_policy(&mdp, gamma, v, &priors).unwrap();
        let mut model = build(&[0., 0.]);
        for estimates in [[17., 2.], [3.75, -4.], [-91., f64::MAX]] {
            let complete = model.update_values(&estimates).unwrap();
            let expected = build(&estimates);
            assert_eq!(model.nodes(), expected.nodes());
            assert_eq!(complete.len(), expected.nodes().len());
            assert_eq!(complete[0], estimates[0]);
            assert_eq!(complete[1], 0.);
            assert_eq!(
                complete[2],
                mdp.action_value(0, 0, gamma, &estimates).unwrap()
            );
        }
    }
}

#[test]
fn invalid_updates_leave_all_previous_decisions_and_afterstates_intact() {
    let mdp = Mdp::new(
        0,
        vec![vec![
            vec![Branch::new(0.5, 0, 0.); 2],
            vec![Branch::new(0.5, 0, f64::MAX); 2],
        ]],
    )
    .unwrap();
    let mut model = FiniteModel::new(&mdp, 1., None).unwrap();
    let original = model.nodes().to_vec();
    for invalid in [&[][..], &[1., 2.], &[f64::INFINITY], &[f64::NAN]] {
        assert_eq!(model.update_values(invalid), Err(Error::Dimensions));
    }
    assert_eq!(model.update_values(&[f64::MAX]), Err(Error::State(2)));
    assert_eq!(model.nodes(), original);
    let next = model.update_values(&[-f64::MAX]).unwrap();
    assert_eq!(next, [-f64::MAX, -f64::MAX, 0.]);
}

#[test]
fn a_frozen_reward_correction_survives_new_bootstrap_values() {
    let mdp = task();
    let mut model = FiniteModel::new(&mdp, 0.5, Some(&[7., 0.]))
        .unwrap()
        .center_chance()
        .unwrap();
    let outcomes = model.nodes()[2].edges.clone();
    let next = model.update_values(&[3., 1.]).unwrap();
    assert_eq!(model.nodes()[2].edges, outcomes);
    assert_eq!(next, [3., 0., 1.9375]);
}

#[test]
fn repeated_proposals_teach_a_new_search_without_changing_the_chance_law() {
    use crate::rl::control::EpsilonGreedy;
    use crate::root::TrainingTargets;
    let mdp = task();
    let mut model = FiniteModel::new(&mdp, 0.5, None).unwrap();
    let live = TrainingTargets {
        policy: vec![(0, 0.5), (0, 0.25), (2, 0.25), (1, 0.)],
        value: Some(3.),
    };
    let done = TrainingTargets {
        policy: vec![],
        value: Some(9.),
    };
    model
        .update_targets([(1, &done), (0, &live)], EpsilonGreedy::GREEDY)
        .unwrap();
    let fresh =
        FiniteModel::with_policy(&mdp, 0.5, &[3., 9.], &[vec![0.75, 0., 0.25], vec![0.; 3]])
            .unwrap();
    assert_eq!(model.nodes(), fresh.nodes());
    let mut sparse = TrainingTargets {
        policy: vec![(0, 1.)],
        value: Some(3.),
    };
    let before = model.nodes.clone();
    assert_eq!(
        model.update_targets([(2, &sparse)], EpsilonGreedy::GREEDY),
        Err(Error::State(2))
    );
    for batch in [
        vec![],
        vec![(0, &sparse), (0, &sparse)],
        vec![(0, &sparse), (1, &sparse)],
    ] {
        assert!(model.update_targets(batch, EpsilonGreedy::GREEDY).is_err());
    }
    for mut bad in [sparse.clone(), live.clone()] {
        bad.value = None;
        assert!(
            model
                .update_targets([(0, &bad)], EpsilonGreedy::UNIFORM)
                .is_err()
        );
        bad.value = Some(f64::NAN);
        assert!(
            model
                .update_targets([(0, &bad)], EpsilonGreedy::GREEDY)
                .is_err()
        );
    }
    for policy in [vec![(1, 1.)], vec![(0, 0.9)], vec![(2, -1.), (0, 2.)]] {
        sparse.policy = policy;
        assert_eq!(
            model.update_targets([(0, &sparse)], EpsilonGreedy::GREEDY),
            Err(Error::State(0))
        );
    }
    assert_eq!(model.nodes, before);
    sparse.policy = vec![(2, 1.)];
    model
        .update_targets([(0, &sparse)], EpsilonGreedy::new(0.25).unwrap())
        .unwrap();
    assert_eq!(model.nodes[0].edges[0].prior, 0.125);
    assert_eq!(model.nodes[0].edges[1].prior, 0.875);
    assert_eq!(model.nodes[0].value, 3.);
    assert_eq!(model.nodes[1..], before[1..]);
}
