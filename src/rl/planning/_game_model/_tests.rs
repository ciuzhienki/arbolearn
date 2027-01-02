//! Rules and model search over the same transitions.

use super::*;
use crate::_testing::{
    Hashed, Tree,
    dice::{Dice, HOLD, PUSH, RISKY, SAFE},
};
use crate::rl::{
    Discrete,
    planning::{OneStep, Planner, Uniform},
    reanalyze,
};
use crate::search::{Config, Noise, Transform};
use std::num::NonZeroU32;

#[test]
fn full_game_and_recurrent_game_share_every_root_statistic_with_afterstates() {
    let a = Discrete::new(Tree(Dice::new(1)), [HOLD, RISKY, SAFE, PUSH]);
    let b = Discrete::new(Tree(Dice::new(2)), [PUSH, SAFE, RISKY]);
    let batch = [(13, &a), (31, &b), (22, &a)];
    for (n, packet) in [(0, 1), (8, 1), (35, 1), (91, 1), (128, 4), (257, 8)] {
        for transform in [Transform::Gumbel, Transform::Standardized] {
            let mut rules = Planner::new(Hashed, n);
            rules.packet = packet;
            rules.config = Config {
                limit_new_terminals: packet > 1,
                transform,
                afterstates: true,
                ..Config::default()
            };
            let expected = rules
                .inspect(batch, |_, out| {
                    (out.actions(), out.played_action(), out.training_targets())
                })
                .unwrap();
            let choices = reanalyze(&mut rules, batch).unwrap();
            let mut recurrent = rules.map_evaluator(GameModel::new);
            let actual = recurrent
                .recurrent()
                .inspect(batch, |_, out| {
                    (out.actions(), out.played_action(), out.training_targets())
                })
                .unwrap();
            assert_eq!(expected, actual, "budget {n} {transform:?}");
            use crate::rl::Policy;
            use crate::rng::Rng;
            assert_eq!(
                choices,
                reanalyze(&mut recurrent.recurrent(), batch).unwrap()
            );
            let mut rules = recurrent.map_evaluator(|model| model.evaluator);
            for ((seed, obs), choice) in batch.into_iter().zip(choices) {
                assert_eq!(rules.act(obs, &mut Rng::new(seed)).unwrap(), choice);
            }
        }
    }
}

#[test]
fn the_bellman_sweep_and_one_transition_horizon_price_the_same_actions() {
    let obs = Discrete::new(Tree(Dice::new(2)), [RISKY, HOLD, PUSH, SAFE]);
    let mut planner = Planner::new(GameModel::new(Hashed), 16);
    planner.spec.noise = Noise::Zero;
    let sweep = OneStep::new(&mut planner.evaluator)
        .values(&[&obs])
        .unwrap();
    let tree = planner
        .recurrent()
        .with_horizon(NonZeroU32::MIN)
        .inspect([(2, &obs)], |_, out| out.actions())
        .unwrap();
    for &(a, value) in &sweep[0].values {
        let action = tree[0].iter().find(|x| x.action == a).unwrap();
        assert_eq!(action.value, Some(value));
    }
}

#[test]
fn incorrect_initial_or_recurrent_evaluations_fail_cleanly_and_can_retry() {
    use crate::game::ZeroSum;
    struct Broken(u8);
    impl Evaluator<Dice> for Broken {
        fn evaluate(&mut self, batch: &[&Dice], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
            Uniform.evaluate(batch, out);
            match self.0 {
                1 => out.clear(),
                2 => out[0].actions[0] = 255,
                3 => {
                    out[0].priors.pop();
                }
                4 if batch.iter().any(|g| g.plies > 0) => out.clear(),
                _ => {}
            }
        }
    }
    let game = Discrete::new(Dice::new(2), [RISKY, HOLD]);
    let mut model = GameModel::new(Broken(1));
    for (flag, err) in [
        (1, Error::EvaluationCount),
        (2, Error::InvalidActions),
        (3, Error::PriorCount),
        (4, Error::EvaluationCount),
    ] {
        model.evaluator.0 = flag;
        assert_eq!(
            OneStep::new(&mut model).values(&[&game]),
            Err(PlanError::Search(err))
        );
    }
    model.evaluator.0 = 0;
    assert!(OneStep::new(&mut model).values(&[&game]).is_ok());
}

#[test]
fn a_new_terminal_can_use_the_same_capacity_as_an_unknown_transition() {
    use crate::driver::{lockstep_until, single};
    use crate::search::Spill;
    let mut last = Dice::new(1);
    last.play(HOLD);
    let obs = Discrete::new(Tree(last), [HOLD]);
    for spill in [Spill::Root, Spill::Lateral] {
        for (limit_new_terminals, first) in [(false, 4), (true, 1)] {
            let mut planner = Planner::new(Uniform, 128);
            planner.config = Config {
                search_single_action: true,
                limit_new_terminals,
                spill,
                ..Config::default()
            };
            let mut tree = planner.start_batch([(3, &obs)]).unwrap().pop().unwrap();
            let mut steps = vec![];
            lockstep_until(
                std::slice::from_mut(&mut tree),
                &mut Uniform,
                4,
                usize::MAX,
                |_, out| {
                    if out.visits().1 > 0 {
                        steps.push(out.visits().1);
                    }
                    steps.len() == 2
                },
            )
            .unwrap();
            assert_eq!(steps, [first, first + 4], "{spill:?} {limit_new_terminals}");
            assert!(tree.drained());
            single(&mut tree, &mut Uniform, 4, || false).unwrap();
            assert_eq!(tree.outcome().visits().1, 128);
        }
    }
}
