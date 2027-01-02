//! Compare new observations on a frozen network against the fixed-batch planner.

use super::*;
use arbolearn::rl::{
    ActionEvaluator, ActionQuery, Env, Runner, Step,
    control::ActionProbability,
    latent::State,
    planning::{Play, Target},
    step_batch,
};
use arbolearn::root::{Rule, TreePolicy};
use arbolearn_device::{LatentPlanner, TreePrecision, nn::LatentNetwork};
use std::num::NonZeroUsize;

fn settings() -> Config {
    Config {
        budget: 7,
        max_depth: Some(3),
        gumbel_scale: 0.5,
        trace_decay: 0.7,
        search_single_action: true,
        ..Config::default()
    }
}

fn compare(
    observations: &[Discrete<State, usize>],
    mut live: LatentPlanner<'_>,
    mut fixed: arbolearn_device::Planner<'_>,
) {
    live.play = Play::Improved;
    fixed.play = Play::Improved;
    for target in [
        Target::Improved,
        Target::Recommended,
        Rule::GREEDY.into(),
        Rule::Visits.into(),
    ] {
        live.target = target;
        fixed.target = target;
        for (i, obs) in observations.iter().enumerate() {
            let indexed = Discrete::new(i, obs.actions.clone());
            let mut r = Rng::new(i as u64 + 231);
            let mut s = r.clone();
            let actual = live.act(obs, &mut r).unwrap();
            let expected = fixed.act(&indexed, &mut s).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(r, s);
            for slot in 0..3 {
                assert_eq!(
                    live.action_probability(obs, &actual, &slot),
                    fixed.action_probability(&indexed, &expected, &slot),
                );
            }
            let actions = [None, obs.actions.first()];
            let queries = actions.map(|action| ActionQuery {
                observation: obs,
                action,
                seed: 7,
            });
            let indexed_queries = actions.map(|action| ActionQuery {
                observation: &indexed,
                action,
                seed: 7,
            });
            assert_eq!(
                live.evaluate_actions(&queries).unwrap(),
                fixed
                    .for_player(0)
                    .evaluate_actions(&indexed_queries)
                    .unwrap()
            );
        }
    }
}

fn compare_trees<R: Copy + Into<arbolearn::root::TreeReadout>>(
    observations: &[Discrete<State, usize>],
    live: LatentPlanner<'_>,
    mut fixed: arbolearn::rl::planning::TreePlanner<arbolearn_device::ForestPlanner<'_, f64>, R>,
) {
    let mut live = live.with_tree_policy(fixed.policy);
    live.inner.play = Play::Improved;
    fixed.inner.play = Play::Improved;
    for (i, obs) in observations.iter().enumerate() {
        let indexed = Discrete::new(i, obs.actions.clone());
        let seed = 197 + i as u64;
        let mut a = Rng::new(seed);
        let mut b = a.clone();
        let step = live.act(obs, &mut a).unwrap();
        assert_eq!(step, fixed.act(&indexed, &mut b).unwrap());
        assert_eq!(a, b);
        let queries = [None, Some(&step.action)];
        let actual = live
            .evaluate_actions(&queries.map(|action| ActionQuery {
                observation: obs,
                action,
                seed,
            }))
            .unwrap();
        let expected = fixed
            .evaluate_actions(&queries.map(|action| ActionQuery {
                observation: &indexed,
                action,
                seed,
            }))
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(step.info.value, Some(actual[0].value));
        assert!(actual[1].probability > 0.);
    }
}

#[test]
fn change_roots_but_keep_the_snapshot() {
    let w = weights(true, 32);
    let start = w.encode(&[0., 0.5, 1.], None).unwrap();
    let mid = w.encode(&[1., 0.5, 0.], Some((&start, 1, 0.25))).unwrap();
    let a = [
        Discrete::new(start.clone(), [2, 0, 1]),
        Discrete::new(mid.clone(), [0]),
    ];
    let b = [Discrete::new(mid, [2, 1]), Discrete::new(start, [1, 0])];
    let network = LatentNetwork::new(&w, 0.91)
        .unwrap()
        .with_projection_limit(2);
    let first = network.prepare(&a).unwrap();
    let cfg = settings();
    let roots = [Root::new(0), Root::new(1)];
    let original = first.search(&roots, cfg).unwrap();
    for batch in [&a, &b] {
        let fixed = Recurrent::from_latent(&w, batch, 0.91)
            .unwrap()
            .with_projection_limit(2)
            .unwrap();
        compare(batch, network.planner(cfg), fixed.planner(cfg));
        for precision in [TreePrecision::F32, TreePrecision::F32Compensated] {
            let live = || network.planner(cfg).with_precision(precision);
            let mut narrow = network.prepare_f32(batch).unwrap();
            if precision == TreePrecision::F32Compensated {
                narrow = narrow.with_compensated_backups();
            }
            compare(batch, live(), narrow.planner(cfg));
            compare_trees(
                batch,
                live(),
                narrow
                    .tree_planner(cfg, TreePolicy::PREDICTED, 1)
                    .with_prior(arbolearn::root::PriorUpdate::new(0.3).with_max_kl(0.04)),
            );
        }
        compare_trees(
            batch,
            network.planner(cfg),
            fixed.tree_planner(cfg, TreePolicy::PREDICTED, 1),
        );
        compare_trees(
            batch,
            network.planner(cfg),
            fixed
                .tree_planner(cfg, TreePolicy::PREDICTED, 1)
                .with_prior(arbolearn::root::PriorUpdate::new(3.).with_max_kl(0.02)),
        );
    }
    drop(network);
    assert_eq!(first.search(&roots, cfg).unwrap(), original);
    #[cfg(feature = "cuda")]
    {
        let gpu = LatentNetwork::new(&w, 0.91)
            .unwrap()
            .with_projection_limit(2)
            .into_cuda(0);
        let first = gpu.prepare(&a).unwrap();
        let expected = first.search(&roots, cfg).unwrap();
        for batch in [&a, &b] {
            let fixed = Recurrent::from_latent(&w, batch, 0.91)
                .unwrap()
                .with_projection_limit(2)
                .unwrap()
                .into_cuda(0);
            compare(batch, gpu.planner(cfg), fixed.planner(cfg));
            for precision in [TreePrecision::F32, TreePrecision::F32Compensated] {
                let live = || gpu.planner(cfg).with_precision(precision);
                let mut narrow = gpu.prepare_f32(batch).unwrap();
                if precision == TreePrecision::F32Compensated {
                    narrow = narrow.with_compensated_backups();
                }
                compare(batch, live(), narrow.planner(cfg));
                compare_trees(
                    batch,
                    live(),
                    narrow
                        .tree_planner(cfg, TreePolicy::PREDICTED)
                        .with_prior(arbolearn::root::PriorUpdate::new(0.3).with_max_kl(0.04)),
                );
            }
            compare_trees(
                batch,
                gpu.planner(cfg),
                fixed.tree_planner(cfg, TreePolicy::PREDICTED),
            );
            compare_trees(
                batch,
                gpu.planner(cfg),
                fixed
                    .tree_planner(cfg, TreePolicy::PREDICTED)
                    .with_prior(arbolearn::root::PriorUpdate::new(3.).with_max_kl(0.02)),
            );
        }
        drop(gpu);
        assert_eq!(first.search(&roots, cfg).unwrap(), expected);
    }
}

#[test]
fn invalid_observations_never_commit_random_draws() {
    let w = weights(false, 5);
    let network = LatentNetwork::new(&w, 0.95).unwrap();
    let good = w.encode(&[0.; 3], None).unwrap();
    let foreign = weights(false, 5).encode(&[0.; 3], None).unwrap();
    let mut live = network.planner(settings()).with_rule(Rule::Visits);
    live.play = Play::Improved;
    let mut rng = Rng::new(81);
    for obs in [
        Discrete::new(foreign, [0]),
        Discrete::new(good.clone(), [0, 0]),
        Discrete::new(good.clone(), [3]),
        Discrete::new(good.clone(), []),
    ] {
        assert!(live.act(&obs, &mut rng).is_err());
        assert_eq!(rng, Rng::new(81));
    }
    let obs = Discrete::new(good, [1, 2]);
    let invalid = ActionQuery {
        observation: &obs,
        action: Some(&0),
        seed: 12,
    };
    assert_eq!(
        live.evaluate_actions(&[invalid]),
        Err(Error::Root { row: 0 })
    );
    assert_eq!(live.evaluate_actions(&[]), Ok(vec![]));
    live.config.budget = 0;
    assert!(live.act(&obs, &mut rng).is_err());
    assert_eq!(rng, Rng::new(81));
    live.config = settings();
    assert!(live.act(&obs, &mut rng).is_ok());
    assert_ne!(rng, Rng::new(81));
}

struct Cue {
    age: usize,
    length: usize,
}

impl Env for Cue {
    type Observation = Discrete<[f32; 3], usize>;
    type Action = usize;
    type Reward = f64;
    type Error = ();

    fn reset(&mut self, _: &mut Rng) -> Result<Self::Observation, ()> {
        self.age = 0;
        Ok(Discrete::new([self.length as f32, 0., 1.], [2, 0]))
    }
    fn step(&mut self, action: &usize, _: &mut Rng) -> Result<Step<Self::Observation>, ()> {
        self.age += 1;
        let x = [0., self.age as f32, *action as f32];
        let r = *action as f64 - 1.;
        if self.age == self.length {
            Ok(Step::terminal(Discrete::new(x, []), r))
        } else {
            Ok(Step::new(Discrete::new(x, [1, 2]), r))
        }
    }
}

#[test]
fn batch_policy_tracks_changing_masks_and_independent_resets() {
    let w = weights(true, 8);
    let network = LatentNetwork::new(&w, 0.8).unwrap();
    let make = || {
        (1..=6)
            .map(|length| Runner::new(w.environment(Cue { age: 0, length }), 100 + length as u64))
            .collect::<Vec<_>>()
    };
    let mut runners = make();
    let mut reference = make();
    let mut policy = network
        .planner_parallel(settings(), NonZeroUsize::new(3).unwrap())
        .with_rule(Rule::Visits);
    let mut scalar = network.planner(settings()).with_rule(Rule::Visits);
    policy.play = Play::Improved;
    scalar.play = Play::Improved;
    let mut samples = Vec::new();
    for _ in 0..13 {
        step_batch(&mut runners, &mut policy, &mut samples).unwrap();
        let expected = reference
            .iter_mut()
            .map(|r| r.step(&mut scalar).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(samples, expected);
    }
}
