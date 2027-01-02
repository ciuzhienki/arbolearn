use super::*;
use crate::_testing::{
    Tree,
    dice::{Dice, HOLD, PUSH, RISKY, SAFE},
};
use crate::game::{HistoryTree, Step, ZeroSum};
use crate::rl::{
    control::{Scores, ValuePolicy},
    planning::{GameModel, Leaf, Nested, Planner, Scored},
    reanalyze,
};
use crate::root::Rule;
use crate::search::Noise;

fn scores(positions: &[&Position<Tree<Dice>>]) -> Result<Vec<Scores<u8, ZeroSum>>, ()> {
    Ok(positions
        .iter()
        .map(|obs| {
            let player = obs.state.to_move();
            assert_eq!(obs.state.0.rolling, None);
            assert!(obs.state.outcome().is_none());
            Scores {
                player,
                values: obs
                    .actions
                    .iter()
                    .map(|&a| {
                        let advantage = (f64::from(a) - 1.) * 0.125;
                        (a, ZeroSum(if player == 0 { advantage } else { -advantage }))
                    })
                    .collect(),
            }
        })
        .collect())
}

#[test]
fn one_value_policy_guides_the_same_search_with_rules_or_recurrent_dynamics() {
    let a = Position::<Tree<Dice>>::new(Tree(Dice::new(1)), [PUSH, RISKY, SAFE, HOLD]);
    let b = Position::<Tree<Dice>>::new(Tree(Dice::new(2)), [HOLD, SAFE, RISKY, PUSH]);
    let batch = [(12, &b), (17, &a), (13, &b)];
    for fields in [ScoreUse::Prior, ScoreUse::Value, ScoreUse::Both] {
        for (visits, packet) in [(0, 1), (17, 1), (68, 4)] {
            let policy = || ValuePolicy::new(scores, Rule::EpsilonGreedy(0.25));
            let scorer = GameLeaves::new(policy(), fields);
            let model = Scored::new(GameModel::new(Uniform), policy(), fields);
            let mut rules = Planner::new(scorer, visits);
            let mut recurrent = Planner::new(model, visits);
            rules.packet = packet;
            recurrent.packet = packet;
            rules.config.limit_new_terminals = true;
            rules.config.afterstates = true;
            recurrent.config = rules.config;
            let want = recurrent
                .recurrent()
                .inspect(batch, |_, out| (out.actions(), out.training_targets()))
                .unwrap();
            let got = rules
                .inspect(batch, |_, out| (out.actions(), out.training_targets()))
                .unwrap();
            assert_eq!(want, got, "{fields:?} {visits} {packet}");
            assert_eq!(
                reanalyze(&mut rules, batch),
                reanalyze(&mut recurrent.recurrent(), batch)
            );
        }
    }
}

#[test]
fn compact_batches_preserve_afterstates_and_terminals_and_recover_from_error() {
    let a = Dice::new(1);
    let mut b = a;
    b.play(HOLD);
    let mut chance = a;
    chance.play(SAFE);
    let mut end = b;
    end.play(HOLD);
    let mut calls = 0;
    let score = |leaves: &mut [Leaf<'_, Dice, u8, ZeroSum>]| {
        calls += 1;
        assert_eq!(leaves.len(), 2);
        for leaf in leaves.iter_mut() {
            leaf.value = Some(ZeroSum(f64::from(leaf.player)));
            leaf.priors.fill(f64::MAX);
        }
        if calls == 1 {
            leaves[1].value = None;
        }
        Ok::<_, ()>(())
    };
    let estimate = 0.125;
    let mut eval =
        GameLeaves::new(score, ScoreUse::Both).with_afterstates(|_: &Dice| ZeroSum(estimate));
    let mut out = vec![];
    let batch = [&a, &chance, &end, &b];
    eval.evaluate(&batch, &mut out);
    assert!(out.is_empty());
    assert_eq!(eval.last_error(), Some(&ScoreError::Invalid { row: 1 }));
    eval.evaluate(&batch, &mut out);
    assert_eq!(eval.last_error(), None);
    assert_eq!(out[0].priors, [1.; 4]);
    assert_eq!(out[0].actions, [HOLD, SAFE, RISKY, PUSH]);
    assert_eq!(out[1].value, ZeroSum(estimate));
    assert_eq!(Some(out[2].value), end.outcome());
    assert!(out[2].actions.is_empty());
    assert_eq!(out[3].value, ZeroSum(1.));
    out.clear();
    eval.evaluate(&[&chance, &end], &mut out);
    assert_eq!(calls, 2);
}

#[test]
fn nested_search_reuses_the_inner_teaching_distribution() {
    let mut game = Dice::new(2);
    game.play(HOLD);
    let obs = Position::<Dice>::new(game, [HOLD, SAFE, RISKY, PUSH]);
    let mut inner = Planner::new(Uniform, 32);
    inner.spec.noise = Noise::Zero;
    let expected = reanalyze(&mut inner, [(95, &obs)]).unwrap().remove(0).info;
    let mut scorer = GameLeaves::new(Nested::new(inner, 95), ScoreUse::Both);
    let mut out = vec![];
    scorer.evaluate(&[&game], &mut out);
    assert_eq!(Some(out[0].value), expected.value);
    for (&action, &prior) in out[0].actions.iter().zip(&out[0].priors) {
        let mass: f64 = expected
            .policy
            .iter()
            .filter(|(a, _)| *a == action)
            .map(|x| x.1)
            .sum();
        assert!((mass - f64::from(prior)).abs() < 1e-7);
    }
}

#[test]
fn history_tree_excludes_forbidden_actions_before_scoring() {
    #[derive(Clone)]
    struct Repetition;
    impl Game for Repetition {
        type Action = u8;
        type Utility = f64;
        fn to_move(&self) -> u8 {
            0
        }
        fn legal_actions(&self, actions: &mut Vec<u8>) {
            actions.extend([1, 2, 3]);
        }
        fn play(&mut self, _: u8) {}
        fn outcome(&self) -> Option<f64> {
            None
        }
        fn try_play(&mut self, action: u8) -> Step<f64> {
            if action == 2 {
                Step::Illegal
            } else {
                Step::Terminal(0.)
            }
        }
    }
    let state = HistoryTree::new(Repetition, (-1., 1.));
    let policy = |batch: &mut [Leaf<'_, HistoryTree<Repetition>, u8>]| {
        assert_eq!(batch[0].observation.actions, [1, 3]);
        batch[0].priors.copy_from_slice(&[0.5, 1.]);
        Ok::<_, ()>(())
    };
    let mut scorer = GameLeaves::new(policy, ScoreUse::Prior);
    let mut out = vec![];
    scorer.evaluate(&[&state], &mut out);
    assert_eq!(out[0].actions, [1, 3]);
    assert_eq!(out[0].priors, [0.5, 1.]);
    assert_eq!(out[0].value, 0.);
}
