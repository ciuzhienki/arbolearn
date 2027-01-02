//! Replay a frozen actor through three model interfaces. No training or sampled data needed.

use super::*;
use arbolearn::{
    model::{Evaluator, Input, Prediction},
    rl::planning::{
        Deterministic, Enumerated, LeafProposal, Model, OneStep, Planner, Proposal, ScoreUse,
        Scored,
    },
    search::Noise,
};
use std::num::NonZeroU32;

type Obs = Discrete<[f32; 1], usize>;

fn step(_: &[f32; 1], action: usize) -> Result<Step<Obs>, ()> {
    match action {
        2 => Ok(Step::new(Discrete::new([2.], [1, 2]), 0.5)),
        1 => Ok(Step::new(Discrete::new([4.], [1]), 3.)),
        _ => Err(()),
    }
}

fn check(node: &Prediction<[f32; 1], usize, f64>, v: f64, legal: &[usize], expected: &[f32]) {
    let Prediction::Decision {
        value,
        actions,
        priors,
        ..
    } = node
    else {
        panic!()
    };
    assert_eq!(actions, legal);
    assert!((*value - v).abs() < 1e-5);
    assert_eq!(priors.len(), expected.len());
    for (a, b) in priors.iter().zip(expected) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn legal_actor_priors_and_critic_backups_guide_the_same_live_tree() {
    let agent = learner();
    let root = view();
    let child = step(&root.state, 2).unwrap().observation;
    for (mut actor, first, second, winner) in [
        (agent.policy(), [0.75, 0.25], [0.1, 0.9], 1),
        (agent.greedy(), [1., 0.], [0., 1.], 2),
    ] {
        let mut proposal = LeafProposal::new(actor.clone());
        let mut direct = vec![];
        let mut generic = vec![];
        let states = [&root, &child];
        Proposal::predict(&mut actor, &states, &mut direct).unwrap();
        proposal.predict(&states, &mut generic).unwrap();
        assert_eq!(direct, generic);
        // The direct root uses the same prior as the planner. Its label can train a student without constructing a PPO draw.
        let labels = proposal.targets(&states).unwrap();
        for (row, expected) in labels.iter().zip(&direct) {
            assert_eq!(row.value, Some(expected.value));
            for ((_, p), w) in row.policy.iter().zip(&expected.policy) {
                assert!((p - w).abs() < 1e-12);
            }
        }
        let mut sampled = actor.clone();
        let action =
            arbolearn::rl::Policy::act(&mut sampled, &root, &mut arbolearn::rng::Rng::new(7))
                .unwrap();
        let decision =
            arbolearn::rl::Policy::act(&mut proposal, &root, &mut arbolearn::rng::Rng::new(7))
                .unwrap();
        assert_eq!(decision.action, action.action);
        assert_eq!(decision.info, labels[0]);

        let mut enumerated = Enumerated::new(step, proposal);
        enumerated.gamma = 0.25;
        let simulator = Deterministic::new(0.25, step, |_| -99.).unwrap();
        let mut model = Scored::new(simulator, actor, ScoreUse::Both);
        let mut roots = vec![];
        model.initial(&[&root], &mut roots);
        check(&roots[0], 1., &[2, 1], &first);
        let input = |action| Input {
            parent: root.state,
            action,
        };
        let mut edges = vec![];
        model.evaluate(&[&input(2), &input(1)], &mut edges);
        check(&edges[0].child, 2., &[1, 2], &second);
        check(&edges[1].child, 4., &[1], &[1.]);

        // The values are the same under either actor. Only the full prior gives the superior action positive mass in sequential halving.
        let q = OneStep::new(&mut model).values(&[&root]).unwrap();
        assert_eq!(q[0].values, [(2, 1.), (1, 4.)]);
        assert_eq!(q, OneStep::new(&mut enumerated).values(&[&root]).unwrap());
        let mut planner = Planner::new(model, 64);
        planner.spec.noise = Noise::Zero;
        planner.config.search_single_action = true;
        let result = planner
            .recurrent()
            .with_horizon(NonZeroU32::MIN)
            .act(&root, &mut Rng::new(7))
            .unwrap();
        assert_eq!(result.action, winner);
        assert!(result.info.policy.iter().all(|(a, _)| [1, 2].contains(a)));
        let value = result.info.value.unwrap();
        if winner == 1 {
            assert!(value > 1. && value <= 4.);
        } else {
            assert_eq!(value, 1.);
        }
    }
}

#[test]
fn categorical_replay_and_depth_one_sweeps_agree_at_mask_and_episode_boundaries() {
    use arbolearn::rl::reanalyze;
    use std::num::NonZeroUsize;

    let agent = learner();
    // The two tied decisions differ only in legal order. Interleave
    // single-action roots so a compact batch has to skip closed edges.
    let roots: [Obs; 4] = [
        Discrete::new([0.], [2, 1]),
        Discrete::new([1.], [1]),
        Discrete::new([0.], [1, 2]),
        Discrete::new([-1.], [2]),
    ];
    let inputs = roots.each_ref();
    let seeds = inputs.map(|obs| (17, obs));
    let queries: Vec<_> = seeds
        .into_iter()
        .flat_map(|(seed, observation)| {
            observation.actions.iter().map(move |action| ActionQuery {
                seed,
                observation,
                action: Some(action),
            })
        })
        .collect();
    let advance = |s: &[f32; 1], a: usize| {
        let invalid = Discrete::new([f32::NAN], []);
        Ok::<_, ()>(if s[0] > 0. {
            Step::terminal(invalid, 3.)
        } else if s[0] < 0. {
            Step {
                discount: 0.,
                ..Step::new(invalid, 5.)
            }
        } else if a == 2 {
            Step {
                observation: Discrete::new([4.], [1]),
                reward: 1.,
                discount: 0.25,
                end: End::Truncated,
            }
        } else {
            Step::new(Discrete::new([-2.], [1, 2]), -1.)
        })
    };
    let steps: Vec<_> = queries
        .iter()
        .map(|q| advance(&q.observation.state, *q.action.unwrap()).unwrap())
        .collect();
    for (mut actor, first) in [(agent.policy(), 0.5), (agent.greedy(), 1.)] {
        let mut leaves = LeafProposal::new(actor.clone());
        let decisions = reanalyze(&mut actor, seeds).unwrap();
        assert_ne!(decisions[0].action, decisions[2].action);
        let proposals = reanalyze(&mut leaves, seeds).unwrap();
        for ((decision, proposal), obs) in decisions.iter().zip(proposals).zip(inputs) {
            assert_eq!(decision.action, proposal.action);
            let mass = if obs.actions.len() == 1 { 1. } else { first };
            assert_eq!(decision.info.probability(), mass);
            assert_eq!(proposal.info.value, Some(f64::from(decision.info.value())));
        }
        let estimates = actor.evaluate_policy(&queries).unwrap();
        assert_eq!(estimates, leaves.evaluate_policy(&queries).unwrap());
        assert_eq!(
            estimates.iter().map(|e| e.probability).collect::<Vec<_>>(),
            [first, 1. - first, 1., first, 1. - first, 1.]
        );

        let values = bootstrap_returns(&steps, &mut actor, 0.5, 11, NonZeroUsize::new(2)).unwrap();
        assert_eq!(values, [1.5, -2., 3., -2., 1.5, 5.]);
        let mut model = Enumerated::new(advance, actor);
        model.gamma = 0.5;
        let rows = OneStep::new(&mut model)
            .with_batch_limit(3)
            .values(&inputs)
            .unwrap();
        assert!(
            rows.into_iter()
                .flat_map(|row| row.values)
                .eq(queries.iter().map(|q| *q.action.unwrap()).zip(values))
        );
    }
}
