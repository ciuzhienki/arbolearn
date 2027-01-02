//! The same recurrent model as a sparse search, a fixed-width batch and an explicit table.

use arbolearn::model::{Evaluator, Input, Prediction, Transition};
use arbolearn::rl::{
    ActionEstimate, ActionEvaluator, ActionQuery, Discrete, Policy, RunnerPool,
    planning::{ActionValues, FiniteModel, Measured, Model, PlanError, Play, Target},
};
use arbolearn::rng::Rng;
use arbolearn::root::Rule;
use arbolearn::utility::GeneralSum;
use arbolearn_device::{CallbackError, Config, Error, ModelPlanner, Table, TreePrecision};
use arbolearn_envs::{FrozenLake, Task};
use std::num::NonZeroUsize;

#[test]
fn chance_predictions_match_a_precompiled_table_on_real_trajectories() {
    let env = FrozenLake::default();
    let mdp = env.model().unwrap();
    let estimates: Vec<_> = (0..mdp.states()).map(|s| s as f64 / 32.).collect();
    let finite = FiniteModel::new(&mdp, 0.97, Some(&estimates)).unwrap();
    let table = Table::from_finite(&finite).unwrap();
    let width = NonZeroUsize::new(finite.width()).unwrap();
    let config = Config {
        budget: 29,
        gumbel_scale: 0.7,
        trace_decay: 0.625,
        max_depth: Some(6),
        search_single_action: true,
        ..Config::default()
    };
    let single = table.to_f32().unwrap();
    let compensated = table.to_f32().unwrap().with_compensated_backups();
    for precision in [
        TreePrecision::F64,
        TreePrecision::F32,
        TreePrecision::F32Compensated,
    ] {
        for target in [
            Target::Improved,
            Target::Recommended,
            Rule::Visits.into(),
            Rule::GREEDY.into(),
        ] {
            let mut live = ModelPlanner::new(Measured::new(finite.clone()), width, config)
                .with_precision(precision)
                .with_workers(NonZeroUsize::new(3).unwrap())
                .with_target(target);
            let mut fixed = match precision {
                TreePrecision::F64 => table.planner_parallel(config, 3),
                TreePrecision::F32 => single.planner_parallel(config, 3),
                TreePrecision::F32Compensated => compensated.planner_parallel(config, 3),
            }
            .with_target(target);
            live.play = Play::Improved;
            fixed.play = Play::Improved;
            let lanes = || RunnerPool::new((13..54).map(|i| env.clone().runner(i))).unwrap();
            let mut expected = Vec::new();
            let mut actual = Vec::new();
            lanes().collect(&mut fixed, 6, &mut expected).unwrap();
            lanes().collect(&mut live, 6, &mut actual).unwrap();
            assert_eq!(actual, expected);
            let counts = live.model.counts();
            assert!(counts.initial_batches < counts.initial_rows);
            assert!(counts.recurrent_batches < counts.recurrent_rows);
            let obs = Discrete::new(0, [3, 0, 1]);
            let queries = [None, Some(&3), Some(&0)].map(|action| ActionQuery {
                observation: &obs,
                action,
                seed: 7,
            });
            assert_eq!(
                live.evaluate_actions(&queries).unwrap(),
                fixed.for_player(0).evaluate_actions(&queries).unwrap()
            );
            for seed in 0..6 {
                let mut a = Rng::new(seed);
                let mut b = Rng::new(seed);
                let got = live.act(&obs, &mut a).unwrap();
                let want = fixed.act(&obs, &mut b).unwrap();
                assert_eq!(got, want);
                assert_eq!(a, b);
            }
        }
    }
}

#[test]
fn direct_q_scores_remain_actionable_with_sparse_ids() {
    let mut planner = ModelPlanner::new(
        ActionValues::new(|&state: &u8, action: usize| state as f64 - action as f64),
        NonZeroUsize::new(8).unwrap(),
        Config {
            budget: 2,
            ..Config::default()
        },
    )
    .with_rule(Rule::GREEDY);
    let observation = Discrete::new(4, [6, 3]);
    let sample = planner.act(&observation, &mut Rng::new(42)).unwrap();
    assert_eq!(sample.action, 3);
    assert_eq!(sample.info.visits, [0, 0, 0, 1, 0, 0, 1, 0]);
    let estimate = |a| ActionQuery {
        observation: &observation,
        action: a,
        seed: 9,
    };
    assert_eq!(
        planner
            .evaluate_actions(&[estimate(Some(&6)), estimate(None)])
            .unwrap(),
        [
            ActionEstimate {
                value: 1.,
                q: -2.,
                probability: 0.
            },
            ActionEstimate::bootstrap(1.)
        ],
    );
    assert!(planner.evaluate_actions(&[estimate(Some(&5))]).is_err());
    planner.config.budget = 1;
    assert!(
        planner
            .evaluate_actions(&[estimate(Some(&6)), estimate(Some(&3))])
            .is_err()
    );
    let mut stream = Rng::new(2);
    let original = stream.clone();
    for obs in [
        Discrete::new(0, [8]),
        Discrete::new(0, [0, 0]),
        Discrete::new(0, []),
    ] {
        assert_eq!(
            planner.act(&obs, &mut stream),
            Err(CallbackError::Search(Error::Root { row: 0 }))
        );
        assert_eq!(stream, original);
    }
}

type Payoff = GeneralSum<2>;

struct TwoPlayers;
impl Model<(), usize> for TwoPlayers {
    type Handle = ();
    type Utility = Payoff;
    fn initial(
        &mut self,
        observations: &[&Discrete<(), usize>],
        out: &mut Vec<Prediction<(), usize, Payoff>>,
    ) {
        out.extend(observations.iter().map(|_| Prediction::Decision {
            handle: (),
            player: 1,
            actions: vec![1, 0],
            priors: vec![1., 1.],
            value: GeneralSum([1., 2.]),
        }));
    }
}
impl Evaluator<(), usize, Payoff> for TwoPlayers {
    fn evaluate(
        &mut self,
        batch: &[&Input<(), usize>],
        out: &mut Vec<Transition<(), usize, Payoff>>,
    ) {
        out.extend(batch.iter().map(|x| Transition {
            reward: if x.action == 1 {
                GeneralSum([0., 3.])
            } else {
                GeneralSum([4., 0.])
            },
            discount: 0.5,
            child: Prediction::Terminal(GeneralSum([2., 4.])),
        }));
    }
}

#[test]
fn teach_the_actor_and_replay_all_coordinates() {
    let mut planner = ModelPlanner::new(
        TwoPlayers,
        NonZeroUsize::new(2).unwrap(),
        Config {
            budget: 2,
            ..Default::default()
        },
    )
    .with_rule(Rule::GREEDY);
    let obs = Discrete::new((), [0, 1]);
    let decision = planner.act(&obs, &mut Rng::new(1)).unwrap();
    assert_eq!(decision.action, 1);
    let queries = [Some(&0), None, Some(&1)].map(|action| ActionQuery {
        observation: &obs,
        action,
        seed: 7,
    });
    let estimates = planner.evaluate_actions(&queries).unwrap();
    let value = GeneralSum([1., 5.]);
    assert_eq!(
        estimates,
        [
            ActionEstimate {
                value,
                q: GeneralSum([5., 2.]),
                probability: 0.
            },
            ActionEstimate::bootstrap(value),
            ActionEstimate {
                value,
                q: value,
                probability: 1.
            },
        ]
    );
}

#[path = "model/tree.rs"]
mod tree;

#[path = "model/lifetime.rs"]
mod lifetime;

#[test]
fn dense_targets_keep_player_coordinates_and_realign_every_action_for_a_sparse_tree() {
    use arbolearn::rl::planning::{Nested, ScoreUse, Scored};
    use arbolearn::root::{self, TrainingTargets};
    use arbolearn::utility::ZeroSum;

    let mut teacher = ModelPlanner::new(
        TwoPlayers,
        NonZeroUsize::new(4).unwrap(),
        Config {
            budget: 2,
            ..Default::default()
        },
    )
    .with_rule(Rule::GREEDY);
    let obs = Discrete::new((), [0, 1]);
    let raw = teacher.act(&obs, &mut Rng::new(1)).unwrap().info;
    let label = TrainingTargets::<usize, Payoff>::try_from(raw.clone()).unwrap();
    assert_eq!(label.policy, [(0, 0.), (1, 1.), (2, 0.), (3, 0.)]);
    assert_eq!(label.value, Some(GeneralSum([1., 5.])));
    assert_eq!(
        TrainingTargets::<usize, ZeroSum>::try_from(raw.clone()),
        Err(root::Error::Dimensions)
    );
    assert_eq!(
        TrainingTargets::<usize>::try_from(raw.clone()),
        Err(root::Error::Dimensions)
    );
    let mut malformed = raw;
    malformed.policy_value[1] = f64::NAN;
    assert_eq!(
        TrainingTargets::<usize, Payoff>::try_from(malformed.clone()),
        Err(root::Error::NonFinite)
    );
    malformed.action = Some(4);
    assert_eq!(
        TrainingTargets::<usize, Payoff>::try_from(malformed.clone()),
        Err(root::Error::Dimensions)
    );
    malformed.action = None;
    assert_eq!(
        TrainingTargets::<usize, Payoff>::try_from(malformed),
        Err(root::Error::NoDecision)
    );

    let mut outer = Scored::new(TwoPlayers, Nested::new(teacher, 1), ScoreUse::Both);
    let mut outputs = vec![];
    outer.initial(&[&obs], &mut outputs);
    assert_eq!(
        outputs,
        [Prediction::Decision {
            handle: (),
            player: 1,
            actions: vec![1, 0],
            priors: vec![1., 0.],
            value: GeneralSum([1., 5.])
        }]
    );
}

#[test]
fn enumerate_a_live_model_once_for_multiple_root_masks_and_seeds() {
    let env = FrozenLake::default();
    let mdp = env.model().unwrap();
    let finite = FiniteModel::new(&mdp, 0.97, None).unwrap();
    let limit = finite.nodes().len();
    let width = NonZeroUsize::new(finite.width()).unwrap();
    let cfg = Config {
        budget: 41,
        gumbel_scale: 0.5,
        trace_decay: 0.75,
        ..Default::default()
    };
    let mut live = ModelPlanner::new(Measured::new(finite), width, cfg);
    let start = Discrete::new(0usize, [0, 1, 2, 3]);
    let batch = NonZeroUsize::new(5).unwrap();
    let table = live.materialize(&[&start], limit, batch, |id| *id).unwrap();
    let stats = live.model.counts();
    assert_eq!(stats.initial_rows, 1);
    assert!(stats.recurrent_rows > 0 && stats.recurrent_rows <= 5 * stats.recurrent_batches);
    assert!(table.states() > 1 && table.states() <= limit);
    let compact = live
        .materialize_f32(&[&start], limit, batch, |id| *id)
        .unwrap();
    let converted = table.to_f32().unwrap();
    let mut narrow = compact.planner(cfg);
    let mut reference = converted.planner(cfg);
    let mut compiled = table.planner(cfg);
    for actions in [vec![0, 1, 2, 3], vec![2, 1], vec![0, 3]] {
        let obs = Discrete::new(0, actions);
        for seed in 0..8 {
            let call = live.act(&obs, &mut Rng::new(seed)).unwrap();
            assert_eq!(
                narrow.act(&obs, &mut Rng::new(seed)).unwrap(),
                reference.act(&obs, &mut Rng::new(seed)).unwrap()
            );
            let saved = compiled.act(&obs, &mut Rng::new(seed)).unwrap();
            assert_eq!(call, saved);
        }
    }
}

#[test]
fn a_batched_scorer_preserves_player_order_and_all_observed_coordinates() {
    use arbolearn::rl::control::{Scorer, ValuePolicy};
    let mut planner = ModelPlanner::new(
        TwoPlayers,
        NonZeroUsize::new(4).unwrap(),
        Config {
            budget: 2,
            ..Default::default()
        },
    )
    .with_workers(NonZeroUsize::new(4).unwrap())
    .with_target(Target::Recommended);
    let a = Discrete::new((), [1, 0]);
    let b = Discrete::new((), [0, 1]);
    assert!(matches!(
        planner.search_forest::<()>([]),
        Err(CallbackError::Search(Error::Dimensions))
    ));
    let mut source = planner.revalued(Rule::GREEDY, 19);
    assert!(source.scores(&[]).unwrap().is_empty());
    let observations = (0..75)
        .map(|row| if row % 2 == 0 { &a } else { &b })
        .collect::<Vec<_>>();
    let scores = source.scores(&observations).unwrap();
    assert_eq!(scores.len(), observations.len());
    let payoffs = [GeneralSum([5., 2.]), GeneralSum([1., 5.])];
    for (scores, obs) in scores.iter().zip(&observations) {
        assert_eq!(scores.player, 1);
        assert_eq!(
            scores.values,
            obs.actions
                .iter()
                .map(|&a| (a, payoffs[a]))
                .collect::<Vec<_>>()
        );
    }
    let mut policy = ValuePolicy::new(source, Rule::GREEDY);
    assert_eq!(policy.act(&b, &mut Rng::new(3)).unwrap().action, 1);
}

#[test]
fn two_decisions_with_chance_recover_sparse_search_and_exact_mdp_values() {
    use arbolearn::{
        rl::{
            control::Scorer,
            mdp::{Branch, Mdp},
            planning::Planner,
        },
        search::{Interior, Noise},
    };
    use std::num::NonZeroU32;
    let edge = |p, x, y| vec![Branch::new(p, 0, x), Branch::new(1. - p, 1, y)];
    let task = Mdp::new(
        0,
        vec![
            vec![edge(0.25, 1., -1.), edge(0.75, 0.5, 0.25)],
            vec![edge(0.25, -0.75, 1.5), edge(0.5, 0.25, 0.)],
        ],
    )
    .unwrap();
    let leaf = [1.25, -0.75];
    let model = FiniteModel::new(&task, 0.8, Some(&leaf)).unwrap();
    let table = Table::from_finite(&model).unwrap();
    let config = Config {
        budget: 1024,
        max_depth: Some(4),
        rule: arbolearn_device::Rule::Uct { c: 100. },
        ..Config::default()
    };
    let mut fast = ModelPlanner::new(
        model.clone(),
        NonZeroUsize::new(model.width()).unwrap(),
        config,
    );
    let obs = [Discrete::new(0, [0, 1]), Discrete::new(1, [1, 0])];
    let batch = obs.each_ref();
    let mut fixed = fast.search_forest(batch.map(|s| (0, s))).unwrap();
    let roots = [0, 1].map(arbolearn_device::Root::new);
    let mut compiled = table.search_forest(&roots, config, 2).unwrap();
    assert_eq!(fixed.columns(), compiled.columns());
    #[cfg(feature = "cuda")]
    let mut gpu = table.cuda(0).search_forest(&roots, config).unwrap();
    let mut plan = Planner::new(model, config.budget);
    plan.spec.noise = Noise::Zero;
    plan.config.interior = Interior::Uct { c: 100. };
    for rule in [
        Rule::GREEDY,
        Rule::EpsilonGreedy(0.4),
        Rule::Boltzmann(0.75),
        Rule::Elite(2),
    ] {
        let exact = task.lookahead(0.8, 2, rule, Some(&leaf)).unwrap();
        let host = plan
            .recurrent()
            .with_horizon(NonZeroU32::new(4).unwrap())
            .revalued(rule, 0)
            .scores(&batch)
            .unwrap();
        let dense = fast.revalued(rule, 0).scores(&batch).unwrap();
        let scores = fixed.revalue(0, rule).unwrap();
        assert_eq!(scores, compiled.revalue(0, rule).unwrap());
        #[cfg(feature = "cuda")]
        let values = gpu.revalue(0, rule).unwrap().values(rule).unwrap();
        for row in 0..2 {
            let reference = exact.source.at(row).unwrap();
            for (i, &slot) in obs[row].actions.iter().enumerate() {
                let expected = reference.values[slot].1;
                let q = scores.scores[row * 2 + slot];
                assert!(
                    (q - expected).abs() < 1e-12,
                    "{rule:?} {row} {slot} {q} {expected}"
                );
                for out in [&host, &dense] {
                    let (a, x) = out[row].values[i];
                    assert_eq!(a, slot);
                    assert!((x - expected).abs() < 1e-12);
                }
            }
            #[cfg(feature = "cuda")]
            assert!(
                (values[row] - reference.targets_with(rule).unwrap().value.unwrap()).abs() < 1e-12
            );
        }
    }
}
