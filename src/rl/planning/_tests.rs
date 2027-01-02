use super::*;
use crate::driver::Evaluated;
use crate::game::Step as Move;
use crate::rl::{End, Env, Runner, returns::lambda_returns};
use crate::search::Noise;

mod _menu;
mod _streams;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Chain(u8);

impl Game for Chain {
    type Action = u8;
    type Utility = f64;
    const REWARDS: bool = true;

    fn to_move(&self) -> u8 {
        u8::from(self.0 == 5)
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        match self.0 {
            0 => out.extend([1, 2, 3]),
            1 | 2 | 6 | 7 => out.extend([7, 8, 9]),
            3 | 5 | 8 | 9 => out.push(1),
            _ => {}
        }
    }

    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if !matches!(self.0, 1 | 2 | 6 | 7) {
            return false;
        }
        let weight = if self.0 == 6 { 0.0 } else { f64::MAX };
        out.extend([(7, f64::MAX), (8, weight), (9, 0.0)]);
        true
    }

    fn try_play(&mut self, a: u8) -> Move<f64> {
        match a {
            2 => Move::Terminal(10.0),
            3 | 7 => Move::Illegal,
            _ => {
                self.play(a);
                Move::Legal
            }
        }
    }

    fn play(&mut self, a: u8) {
        assert!(a == 1 || a == 8 || a == 9);
        self.0 = if self.0 == 7 { 0 } else { self.0 + 1 };
    }

    fn reward(&self, _: u8) -> (f64, f64) {
        match self.0 {
            0 => (2.0, 0.5),
            1 => (3.0, 0.5),
            2 => (-1.0, 0.8),
            3 => (5.0, 0.25),
            8 => (0.0, 1.2),
            9 => (f64::NAN, 1.0),
            _ => (0.0, 1.0),
        }
    }

    fn outcome(&self) -> Option<f64> {
        (self.0 == 4).then_some(12.0)
    }
}

#[test]
fn real_decisions_include_sampled_chance_moves_and_one_terminal_payoff() {
    let mut rng = Rng::new(19);
    let mut env = GameEnv::new(|_| Chain(7));
    assert_eq!(env.step(&1, &mut rng), Err(GameError::ResetRequired));
    let first = env.reset(&mut rng).unwrap();
    assert_eq!(first, Discrete::new(Chain(0), [1, 2]));
    for a in [3, 90] {
        assert_eq!(env.step(&a, &mut rng), Err(GameError::InvalidAction));
    }
    let next = env.step(&1, &mut rng).unwrap();
    assert_eq!(next.observation, Discrete::new(Chain(3), [1]));
    assert_eq!(next.end, End::Continuing);
    assert_eq!(next.reward, 3.25);
    assert_eq!(next.continuation(), 0.2);
    let terminal = env.step(&1, &mut rng).unwrap();
    assert_eq!(
        terminal,
        crate::rl::Step::terminal(Discrete::new(Chain(4), []), 8.0)
    );
    assert_eq!(env.step(&1, &mut rng), Err(GameError::ResetRequired));
    env.reset(&mut rng).unwrap();
    let path = env.step(&2, &mut rng).unwrap();
    assert_eq!(
        path,
        crate::rl::Step::terminal(Discrete::new(Chain(0), []), 7.0)
    );
}

#[test]
fn malformed_games_fail_before_returning_training_data() {
    let mut rng = Rng::new(1);
    for (stage, error) in [
        (1, GameError::InitialReward),
        (4, GameError::NoDecision),
        (5, GameError::InvalidPlayer),
        (6, GameError::InvalidChance),
        (10, GameError::NoDecision),
    ] {
        assert_eq!(GameEnv::new(|_| Chain(stage)).reset(&mut rng), Err(error));
    }
    for (stage, error) in [
        (0, GameError::ChanceLimit),
        (8, GameError::InvalidDiscount),
        (9, GameError::NonFinite),
    ] {
        let mut env = GameEnv::new(|_| Chain(stage)).with_chance_limit(1);
        env.reset(&mut rng).unwrap();
        assert_eq!(env.step(&1, &mut rng), Err(error));
    }
}

#[test]
fn planning_records_legal_training_targets_without_playing_simulations_in_the_env() {
    for play in [Play::Recommended, Play::Improved, Play::Mode] {
        let mut planner = Planner::new(Uniform, 32);
        planner.play = play;
        planner.spec.noise = Noise::Zero;
        planner.spec.exclude.push(2);
        let mut runner = Runner::new(GameEnv::new(|_| Chain(0)), 13);
        let a = runner.step(&mut planner).unwrap();
        assert_eq!(a.action, 1);
        assert_eq!(a.next.observation.state, Chain(3));
        assert_eq!(a.info.policy.len(), 2);
        assert_eq!(a.info.policy.iter().find(|p| p.0 == 1).unwrap().1, 1.0);
        assert!(a.info.value.is_some());
        let b = runner.step(&mut planner).unwrap();
        assert_eq!(b.action, 1);
        assert_eq!(b.next.end, End::Terminated);
        assert_eq!(runner.elapsed(), 2);
        let targets = lambda_returns(&[a, b], 1.0, 1.0, |_| panic!()).unwrap();
        assert!((targets[0] - 4.85).abs() < 1e-12);
        assert_eq!(targets[1], 8.0);
    }
}

#[test]
fn planning_cannot_exceed_the_observed_action_set() {
    let mut rng = Rng::new(45);
    let mut p = Planner::new(Uniform, 16);
    let obs = Discrete::new(Chain(0), [2]);
    assert_eq!(p.act(&obs, &mut rng).unwrap().action, 2);
    p.spec.exclude.push(2);
    for play in [Play::Recommended, Play::Improved, Play::Mode] {
        p.play = play;
        assert_eq!(p.act(&obs, &mut rng), Err(PlanError::NoAction));
    }
    for actions in [vec![4], vec![1, 1]] {
        assert_eq!(
            p.act(&Discrete::new(Chain(0), actions), &mut rng),
            Err(PlanError::Search(search::Error::InvalidActions))
        );
    }
    p.spec.budget = None;
    assert_eq!(p.act(&obs, &mut rng), Err(PlanError::Unbounded));
}

#[test]
fn weighted_indices_scale_finite_weights_and_preserve_the_stream_on_failure() {
    let mut rng = Rng::new(16);
    for weights in [
        vec![],
        vec![0.0],
        vec![-0.1, 1.0],
        vec![1.0, f64::INFINITY],
        vec![f64::NAN],
    ] {
        assert_eq!(rng.weighted_index(weights.into_iter()), None);
    }
    let mut other = Rng::new(16);
    for _ in 0..100 {
        let expected = other.weighted_index([0.0, 1.0, 1.0].into_iter()).unwrap();
        assert_eq!(
            rng.weighted_index([0.0, f64::MAX, f64::MAX].into_iter()),
            Some(expected)
        );
    }
}

#[test]
fn batched_planning_shares_inference_and_matches_single_tree_samples() {
    use crate::_testing::tictactoe::TicTacToe;
    use crate::game::ZeroSum;
    struct Counter(usize);
    impl Evaluator<TicTacToe> for Counter {
        fn evaluate(&mut self, batch: &[&TicTacToe], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
            self.0 = self.0.max(batch.len());
            Uniform.evaluate(batch, out);
        }
    }
    let make = || {
        (3..7)
            .map(|seed| Runner::new(GameEnv::new(|_| TicTacToe::default()), seed))
            .collect::<Vec<_>>()
    };
    let mut lanes = make();
    let mut independent = make();
    let mut batch = Planner::new(Counter(0), 24);
    let mut single = Planner::new(Uniform, 24);
    batch.play = Play::Improved;
    single.play = Play::Improved;
    let mut out = Vec::new();
    for _ in 0..14 {
        super::super::step_batch(&mut lanes, &mut batch, &mut out).unwrap();
        for (row, lane) in out.iter().zip(&mut independent) {
            assert_eq!(*row, lane.step(&mut single).unwrap());
        }
    }
    assert!(batch.evaluator.0 >= 4);
}

#[test]
fn action_queries_use_the_same_improved_policy_as_the_rules_search() {
    use crate::rl::{ActionEvaluator, ActionQuery};
    let mut planner = Planner::new(Uniform, 32);
    let obs = Discrete::new(Chain(0), [1, 2]);
    let query = |action| ActionQuery {
        seed: 91,
        observation: &obs,
        action,
    };
    let targets = planner
        .evaluate_actions(&[query(Some(&1)), query(None), query(Some(&2))])
        .unwrap();
    let actual = planner.act(&obs, &mut Rng::new(91)).unwrap();
    assert_eq!(actual.info.value, Some(targets[1].value));
    assert_eq!(targets[0].value, targets[2].value);
    assert_eq!(actual.info.policy.len(), 2);
    assert!(actual.info.policy.contains(&(1, targets[0].probability)));
    assert!(actual.info.policy.contains(&(2, targets[2].probability)));
    assert!(planner.evaluate_actions(&[query(Some(&3))]).is_err());
}

#[test]
fn direct_and_one_step_treat_the_same_off_policy_action_consistently() {
    use crate::rl::{
        ActionEvaluator, ActionQuery, Step, Transition,
        control::{EpsilonGreedy, QTable},
        returns::{TraceConfig, reanalyze_returns},
    };
    let mut table = QTable::default();
    table.set(1, 8, 4.).unwrap();
    table.set(1, 9, 2.).unwrap();
    let mut model = ActionValues::new(|s: &usize, a: u8| table.value(s, &a));
    let mut direct = table.policy(EpsilonGreedy::GREEDY);
    let mut look = OneStep::new(&mut model);
    let obs = Discrete::new(1, [9, 8]);
    let query = |action| ActionQuery {
        seed: 7,
        observation: &obs,
        action,
    };
    let cases = [query(Some(&8)), query(Some(&9)), query(None)];
    assert_eq!(
        direct.evaluate_actions(&cases).unwrap(),
        look.evaluate_actions(&cases).unwrap()
    );
    let rows = [
        Transition {
            observation: Discrete::new(0, [7]),
            action: 7,
            info: 1.,
            next: Step::new(obs.clone(), 1.),
        },
        Transition {
            observation: obs,
            action: 9,
            info: 0.5,
            next: Step::terminal(Discrete::new(2, []), 99.),
        },
    ];
    let targets =
        reanalyze_returns(&rows, &mut look, TraceConfig::default(), |&p| Some(p)).unwrap();
    assert_eq!(targets, [5., 99.]);
    assert_eq!(
        targets,
        reanalyze_returns(&rows, &mut direct, TraceConfig::default(), |&p| Some(p)).unwrap()
    );
}

#[test]
fn one_root_rule_controls_games_models_reanalysis_and_off_policy_queries() {
    use crate::rl::{ActionEvaluator, ActionQuery, reanalyze};
    let mut game = Planner::new(Uniform, 32).with_rule(Rule::EpsilonGreedy(1.));
    game.play = Play::Improved;
    game.spec.noise = Noise::Zero;
    let obs = Discrete::new(Chain(0), [1, 2]);
    let rows = reanalyze(&mut game, [(7, &obs), (8, &obs)]).unwrap();
    for (seed, row) in [7, 8].into_iter().zip(rows) {
        assert_eq!(game.act(&obs, &mut Rng::new(seed)).unwrap(), row);
        assert_eq!(row.info.policy, [(1, 0.5), (2, 0.5)]);
        let q = game
            .evaluate_actions(&[ActionQuery {
                seed,
                observation: &obs,
                action: Some(&2),
            }])
            .unwrap()[0];
        assert_eq!(q.probability, 0.5);
        assert_eq!(q.value, row.info.value.unwrap());
    }
    game.target = Rule::Elite(3).into();
    assert_eq!(
        game.act(&obs, &mut Rng::new(5)),
        Err(PlanError::InvalidPolicy)
    );

    let scores = ActionValues::new(|_: &u8, a: i32| f64::from(a));
    let mut planner = Planner::new(scores, 2).with_rule(Rule::EpsilonGreedy(0.4));
    planner.spec.noise = Noise::Zero;
    planner.play = Play::Improved;
    let input = Discrete::new(0, [9, 4]);
    let mut model = planner.recurrent();
    let query = |action| ActionQuery {
        seed: 8,
        observation: &input,
        action,
    };
    let estimates = model
        .evaluate_actions(&[query(Some(&4)), query(None)])
        .unwrap();
    let actual = model.act(&input, &mut Rng::new(8)).unwrap();
    assert_eq!(actual.info.policy, [(9, 0.8), (4, 0.2)]);
    assert_eq!(actual.info.value, Some(8.));
    assert_eq!(estimates[0].q, 4.);
    assert_eq!(estimates[0].probability, 0.2);
    assert_eq!(estimates[0].value, estimates[1].value);
    assert_eq!(estimates[0].value, 8.);
}

#[test]
fn recommended_target_retains_the_chosen_q_and_the_probability_of_other_recorded_actions() {
    use crate::rl::{ActionEvaluator, ActionQuery};
    let scores = ActionValues::new(|_: &u8, a: i32| f64::from(a));
    let mut planner = Planner::new(scores, 8).with_target(Target::Recommended);
    planner.spec.noise = Noise::Zero;
    planner.play = Play::Improved;
    let input = Discrete::new(0u8, [7, 4, 1]);
    let mut model = planner.recurrent();
    let decision = model.act(&input, &mut Rng::new(8)).unwrap();
    assert_eq!(decision.action, 7);
    assert_eq!(decision.info.value, Some(7.));
    assert_eq!(decision.info.policy, [(7, 1.), (4, 0.), (1, 0.)]);
    let queries = [Some(&4), Some(&7), None].map(|action| ActionQuery {
        observation: &input,
        seed: 8,
        action,
    });
    let estimates = model.evaluate_actions(&queries).unwrap();
    assert!(estimates.iter().all(|e| e.value == 7.));
    assert_eq!(estimates[0].probability, 0.);
    assert_eq!(estimates[0].q, 4.);
    assert_eq!(estimates[1].probability, 1.);
    let single = Discrete::new(0u8, [4]);
    let forced = model.act(&single, &mut Rng::new(8)).unwrap();
    assert_eq!(forced.info.policy, [(4, 1.)]);
    assert_eq!(forced.info.value, Some(0.));
    let q = model
        .evaluate_actions(&[ActionQuery {
            observation: &single,
            seed: 8,
            action: Some(&4),
        }])
        .unwrap();
    assert_eq!(q[0].q, 0.);
    assert_eq!(q[0].probability, 1.);
}

#[test]
fn teacher_mode_keeps_the_target_and_the_recommendation_stream() {
    let input = Discrete::new(0u8, [1, 9]);
    let mut stream = Rng::new(85);
    let mut planner = Planner::new(ActionValues::new(|_: &u8, a: i32| f64::from(a)), 8)
        .with_rule(Rule::EpsilonGreedy(1.));
    planner.spec.noise = Noise::Zero;
    let best = planner.recurrent().act(&input, &mut stream).unwrap();
    assert_eq!(best.action, 9);
    planner.play = Play::Mode;
    let mut rng = Rng::new(85);
    let chosen = planner.recurrent().act(&input, &mut rng).unwrap();
    assert_eq!(rng, stream);
    assert_eq!(chosen.action, 1);
    assert_eq!(chosen.info, best.info);
    assert_eq!(chosen.info.policy, [(1, 0.5), (9, 0.5)]);
}

#[test]
fn retained_trees_use_the_same_seeds_masks_and_batches_as_reanalysis() {
    use crate::_testing::{
        Tree,
        dice::{Dice, HOLD, PUSH, RISKY},
    };
    use crate::rl::reanalyze;
    let mut planner = Planner::new(Uniform, 28);
    planner.packet = 4;
    let a = Discrete::new(Tree(Dice::new(2)), [HOLD, RISKY, PUSH]);
    let b = Discrete::new(Tree(Dice::new(1)), [RISKY, PUSH]);
    let inputs = [(29, &a), (81, &b), (19, &a)];
    let labels = reanalyze(&mut planner, inputs).unwrap();
    let mut planner = planner.with_batch_limit(2);
    assert_eq!(reanalyze(&mut planner, inputs).unwrap(), labels);
    let trees = planner.search_batch(inputs).unwrap();
    assert_eq!(trees.len(), inputs.len());
    for ((tree, expected), (_, obs)) in trees.iter().zip(labels).zip(inputs) {
        let result = tree.outcome();
        assert_eq!(result.played_action(), Some(expected.action));
        let mut raw = result.training_targets();
        assert!(
            raw.policy
                .iter()
                .all(|(a, p)| obs.actions.contains(a) || *p == 0.)
        );
        raw.policy.retain(|(a, _)| obs.actions.contains(a));
        assert_eq!(raw, expected.info);
        assert!(
            expected
                .info
                .policy
                .iter()
                .all(|(a, _)| obs.actions.contains(a))
        );
    }
    let bad = Discrete::new(Tree(Dice::new(1)), [HOLD, HOLD]);
    assert!(matches!(
        planner.search_batch([(7, &a), (15, &bad)]),
        Err(PlanError::Search(search::Error::InvalidActions))
    ));
    assert!(planner.search_batch::<Tree<Dice>>([]).unwrap().is_empty());
}

#[test]
fn game_model_keeps_path_terminals_and_chance_laws_before_environment_sampling() {
    let mut model = GameModel::new(Uniform);
    let obs = Discrete::new(Chain(0), [1, 2]);
    let next = Discrete::new(Chain(3), [1]);
    let labels = OneStep::new(&mut model).values(&[&obs, &next]).unwrap();
    // The chance afterstate has prediction zero. It is a separate step.
    assert_eq!(labels[0].values, [(1, 2.), (2, 7.)]);
    assert_eq!(labels[1].values, [(1, 8.)]);
    let mut planner = Planner::new(model, 32);
    assert_eq!(
        planner
            .recurrent()
            .act(&obs, &mut Rng::new(1))
            .unwrap()
            .action,
        2
    );
    let invalid = Discrete::new(Chain(0), [1, 2, 3]);
    assert_eq!(
        planner.recurrent().act(&invalid, &mut Rng::new(1)),
        Err(PlanError::Search(search::Error::InvalidActions))
    );
    for (stage, error) in [
        (8, search::Error::InvalidDiscount),
        (9, search::Error::NonFiniteValue),
    ] {
        let row = Discrete::new(Chain(stage), [1]);
        assert_eq!(
            OneStep::new(&mut planner.evaluator).values(&[&row]),
            Err(PlanError::Search(error))
        );
    }
    assert_eq!(
        OneStep::new(&mut planner.evaluator)
            .values(&[&next])
            .unwrap()[0]
            .values,
        [(1, 8.)]
    );
}
