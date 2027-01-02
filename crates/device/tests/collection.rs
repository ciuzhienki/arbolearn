use arbolearn::rl::{
    ActionEstimate, ActionEvaluator, ActionQuery, Discrete, Policy,
    control::{ActionProbability, Collector, CriticError, EpsilonGreedy, Error, QTable, Scores},
    mdp::{Branch, Mdp},
    planning::{ActionValues, Play},
    reanalyze,
};
use arbolearn::rng::Rng;
use arbolearn::root::Rule;
use arbolearn_device::{Config, ModelPlanner, Table};
use std::num::NonZeroUsize;

fn table() -> Table {
    let mdp = Mdp::new(
        0,
        vec![
            (0..4).map(|a| vec![Branch::new(1., 1, a as f64)]).collect(),
            vec![vec![]; 4],
        ],
    )
    .unwrap();
    Table::from_mdp(&mdp, 1., None).unwrap()
}

#[test]
fn table_and_recurrent_collection_use_the_same_legal_exploration_mass() {
    let table = table();
    let config = Config {
        budget: 16,
        ..Config::default()
    };
    let obs = Discrete::new(0, [2, 0]);
    let explore = EpsilonGreedy::new(0.5).unwrap();
    for play in [Play::Improved, Play::Mode, Play::Recommended] {
        let rule = Rule::EpsilonGreedy(1.);
        let mut planner = table.planner_parallel(config, 3).with_rule(rule);
        planner.play = play;
        let mut actor = Collector::new(planner).with_exploration(explore);
        let scores = ActionValues::new(|_: &usize, a: usize| a as f64);
        let mut model =
            ModelPlanner::new(scores, NonZeroUsize::new(4).unwrap(), config).with_rule(rule);
        model.play = play;
        let mut teacher = Collector::new(model).with_exploration(explore);
        let roots = || (0..32).map(|seed| (seed, &obs));
        let batch = reanalyze(&mut actor, roots()).unwrap();
        assert_eq!(batch, reanalyze(&mut teacher, roots()).unwrap());
        #[cfg(feature = "cuda")]
        {
            let gpu = table.cuda(0);
            let mut planner = gpu.planner(config).with_rule(rule);
            planner.play = play;
            let mut actor = Collector::new(planner).with_exploration(explore);
            assert_eq!(batch, reanalyze(&mut actor, roots()).unwrap());
        }
        let mut seen = [false; 2];
        for (seed, d) in batch.into_iter().enumerate() {
            assert_eq!(d, actor.act(&obs, &mut Rng::new(seed as u64)).unwrap());
            assert_eq!(d.info.targets.improved, [0.5, 0., 0.5, 0.]);
            assert!(obs.actions.contains(&d.action));
            seen[usize::from(d.action == 2)] = true;
            let expected = match play {
                Play::Improved => 0.5,
                Play::Mode if d.action == 0 => 0.75,
                Play::Recommended if d.action == 2 => 0.75,
                _ => 0.25,
            };
            assert_eq!(d.info.probability, expected);
        }
        assert_eq!(seen, [true, true]);
    }
}

#[test]
fn an_independent_critic_covers_recorded_but_unvisited_slots() {
    let table = table();
    let obs = Discrete::new(0, [3, 0, 1]);
    let mut q = QTable::default();
    for &a in &obs.actions {
        q.set(0, a, -8. * a as f64 + 2.).unwrap();
    }
    let cfg = Config {
        budget: 1,
        gumbel_scale: 0.7,
        ..Default::default()
    };
    let rule = Rule::Visits;
    let mut direct = table.planner(cfg).with_rule(rule);
    let mut rng = Rng::new(5);
    let chosen = direct.act(&obs, &mut rng).unwrap();
    let mut actor = table
        .planner_parallel(cfg, 3)
        .with_rule(rule)
        .with_critic(&q);
    let mut next = Rng::new(5);
    let d = actor.act(&obs, &mut next).unwrap();
    assert_eq!(next.state(), rng.state());
    assert_eq!(chosen.action, d.action);
    assert_eq!(d.info.value, Some(2. - 8. * chosen.action as f64));
    let policy: Vec<_> = chosen.info.improved.into_iter().enumerate().collect();
    assert_eq!(d.info.policy, policy);
    let queries = [Some(&3), Some(&0), Some(&1), None].map(|action| ActionQuery {
        seed: 5,
        observation: &obs,
        action,
    });
    let labels = actor.evaluate_actions(&queries).unwrap();
    for (target, &a) in labels.iter().zip(&obs.actions) {
        assert_eq!(target.value, d.info.value.unwrap());
        assert_eq!(target.q, 2. - 8. * a as f64);
        assert_eq!(target.probability, f64::from(a == chosen.action));
    }
    assert_eq!(labels[3], ActionEstimate::bootstrap(labels[0].value));
    let scores = ActionValues::new(|_: &usize, a: usize| a as f64);
    let mut recurrent = ModelPlanner::new(scores, NonZeroUsize::new(4).unwrap(), cfg)
        .with_rule(rule)
        .with_critic(&q);
    assert_eq!(recurrent.evaluate_actions(&queries).unwrap(), labels);
    #[cfg(feature = "cuda")]
    {
        let gpu = table.cuda(0);
        let mut actor = gpu.planner(cfg).with_rule(rule).with_critic(&q);
        assert_eq!(actor.evaluate_actions(&queries).unwrap(), labels);
    }
}

#[test]
fn converting_a_device_report_preserves_play_probabilities_and_exploration() {
    let table = table();
    let obs = Discrete::new(0, [2, 0]);
    let mut q = QTable::default();
    q.set(0, 2, -4.).unwrap();
    q.set(0, 0, 8.).unwrap();
    let rule = Rule::EpsilonGreedy(1.);
    let noise = EpsilonGreedy::new(0.25).unwrap();
    let roots = || (0..32).map(|seed| (seed, &obs));
    for play in [Play::Recommended, Play::Mode, Play::Improved] {
        let config = Config {
            budget: 8,
            ..Config::default()
        };
        let planner = || {
            let mut p = table.planner(config).with_rule(rule);
            p.play = play;
            p
        };
        let mut direct = Collector::new(planner()).with_exploration(noise);
        let mut actor = Collector::new(planner().with_critic(&q)).with_exploration(noise);
        let mut model = ModelPlanner::new(
            ActionValues::new(|_: &usize, a: usize| a as f64),
            NonZeroUsize::new(4).unwrap(),
            config,
        )
        .with_rule(rule);
        model.play = play;
        let mut recurrent = Collector::new(model.with_critic(&q)).with_exploration(noise);
        let expected = reanalyze(&mut direct, roots()).unwrap();
        let actual = reanalyze(&mut actor, roots()).unwrap();
        assert_eq!(actual, reanalyze(&mut recurrent, roots()).unwrap());
        for (before, after) in expected.into_iter().zip(actual) {
            assert_eq!(before.action, after.action);
            assert_eq!(before.info.probability, after.info.probability);
            assert_eq!(after.info.targets.value, Some(2.));
            assert_eq!(
                after.info.targets.policy,
                [(0, 0.5), (1, 0.), (2, 0.5), (3, 0.)]
            );
        }
    }
}

#[test]
fn a_wrong_coordinate_count_never_calls_the_critic_or_consumes_a_draw() {
    use arbolearn::utility::GeneralSum;
    let table = table();
    let mut policy = table.planner(Config {
        gumbel_scale: 1.,
        ..Config::default()
    });
    policy.play = Play::Improved;
    let mut calls = 0;
    let critic = |_: &[&Discrete<usize, usize>]| {
        calls += 1;
        Ok::<_, ()>(Vec::<Scores<usize, GeneralSum<2>>>::new())
    };
    let mut combined = policy.with_critic(critic);
    let obs = Discrete::new(0, [0, 1, 2]);
    let mut rng = Rng::new(1234);
    let saved = rng.state();
    let error = CriticError::Invalid {
        row: 0,
        error: Error::WrongValueCount,
    };
    assert_eq!(combined.act(&obs, &mut rng), Err(error.clone()));
    assert_eq!(rng.state(), saved);
    let queries = [ActionQuery {
        seed: 3,
        observation: &obs,
        action: None,
    }];
    assert_eq!(combined.evaluate_actions(&queries), Err(error));
    assert_eq!(calls, 0);
}

#[test]
fn unsupported_actions_have_zero_behavior_mass_in_both_planners() {
    let table = table();
    let obs = Discrete::new(0, [0, 2]);
    for play in [Play::Improved, Play::Mode, Play::Recommended] {
        let cfg = Config::default();
        let mut planner = table.planner(cfg);
        planner.play = play;
        let mut model = ModelPlanner::new(
            ActionValues::new(|_: &usize, a: usize| a as f64),
            NonZeroUsize::new(4).unwrap(),
            cfg,
        );
        model.play = play;
        let left = planner.act(&obs, &mut Rng::new(22)).unwrap();
        let right = model.act(&obs, &mut Rng::new(22)).unwrap();
        for outside in [1, 3, 4, usize::MAX] {
            assert_eq!(planner.action_probability(&obs, &left, &outside), Some(0.));
            assert_eq!(model.action_probability(&obs, &right, &outside), Some(0.));
        }
    }
}
