use super::*;
use crate::_testing::tictactoe::TicTacToe;
use crate::rl::{
    Policy, Step,
    control::{Collector, EpsilonGreedy},
    planning::{ActionValues, Candidates, Generator, Uniform},
    reanalyze,
};
use crate::rng::Rng;
use crate::root::Rule;
use crate::sampled::Pooling;
use crate::search::Noise;
use std::num::NonZeroU16;

#[test]
fn one_step_and_a_terminal_sweep_explore_the_same_actions_on_the_same_stream() {
    use crate::rl::{control::ValuePolicy, planning::OneStep};
    let obs = Discrete::new(0u8, [9, 8, 3]);
    let score = |_: &u8, a: i32| f64::from(a >= 8);
    let mut a = ActionValues::new(score);
    let mut b = ActionValues::new(score);
    let explore = EpsilonGreedy::new(0.375).unwrap();
    let mut direct = Collector::new(OneStep::new(&mut a)).with_exploration(explore);
    let actor =
        ValuePolicy::new(OneStep::new(&mut b), Rule::Argmax).with_selection(Selection::Mode);
    let mut sweep = Collector::new(actor).with_exploration(explore);
    let seeds = || (0..64).map(|s| (s, &obs));
    let rows = reanalyze(&mut direct, seeds()).unwrap();
    for (d, t) in rows
        .into_iter()
        .zip(reanalyze(&mut sweep, seeds()).unwrap())
    {
        assert_eq!(d.action, t.action);
        assert_eq!(d.info.probability, t.info.probability);
        assert_eq!(d.info.probability, if d.action == 9 { 0.75 } else { 0.125 });
        assert_eq!(d.info.targets.values, [(9, 1.), (8, 1.), (3, 0.)]);
        assert_eq!(t.info.targets.policy, [(9, 1.), (8, 0.), (3, 0.)]);
    }
}

#[test]
fn the_play_rule_determines_behavior_with_the_same_teaching_distribution() {
    let obs = Discrete::new(0u8, [1, 9]);
    for play in [Play::Mode, Play::Recommended, Play::Improved] {
        let mut planner = Planner::new(ActionValues::new(|_: &u8, a: i32| f64::from(a)), 8)
            .with_rule(Rule::EpsilonGreedy(1.));
        planner.play = play;
        planner.spec.noise = Noise::Zero;
        let mut actor =
            Collector::new(planner.recurrent()).with_exploration(EpsilonGreedy::new(0.5).unwrap());
        let choices = reanalyze(&mut actor, (0..32).map(|s| (s, &obs))).unwrap();
        let mut seen = [false; 2];
        for (seed, d) in choices.into_iter().enumerate() {
            seen[usize::from(d.action == 9)] = true;
            assert_eq!(d, actor.act(&obs, &mut Rng::new(seed as u64)).unwrap());
            assert_eq!(d.info.targets.policy, [(1, 0.5), (9, 0.5)]);
            let p = match play {
                Play::Improved => 0.5,
                Play::Recommended if d.action == 9 => 0.75,
                Play::Mode if d.action == 1 => 0.75,
                _ => 0.25,
            };
            assert_eq!(d.info.probability, p);
        }
        assert_eq!(seen, [true, true]);
    }
}

#[test]
fn a_masked_game_reports_the_mass_conditioned_on_each_noisy_tree() {
    let mut planner = Planner::new(Uniform, 11);
    planner.play = Play::Improved;
    let obs = Discrete::new(TicTacToe::default(), [1, 4, 8]);
    let mut actor = Collector::new(planner);
    for seed in 0..8 {
        let mut plain = Rng::new(seed);
        let expected = actor.policy.act(&obs, &mut plain).unwrap();
        let mut recorded = Rng::new(seed);
        let d = actor.act(&obs, &mut recorded).unwrap();
        assert_eq!(plain, recorded);
        assert_eq!(expected.action, d.action);
        assert_eq!(expected.info, d.info.targets);
        assert!(obs.actions.contains(&d.action));
        let p = expected
            .info
            .policy
            .iter()
            .find(|(a, _)| *a == d.action)
            .unwrap()
            .1;
        assert!((p - d.info.probability).abs() < 1e-15);
    }
}

#[test]
fn sampled_fixed_and_pooled_menus_sum_the_mass_of_duplicate_physical_actions() {
    let make = || Generator::new(|_: &(), rng| rng.open01() < 0.5, |_| 0.);
    let reward = |_: &(), &a: &bool| Ok::<_, ()>(Step::terminal((), f64::from(a)));
    let mut sampled = SampledPlanner::sweep(|s, a, _: &mut Rng| reward(s, a), make(), 8);
    let candidates = Candidates::new(NonZeroU16::new(8).unwrap(), reward, make());
    let mut fixed = Planner::new(candidates, 16);
    sampled.play = Play::Improved;
    fixed.play = Play::Improved;
    let mut actor = Collector::new(sampled);
    let mut fixed = Collector::new(fixed.proposed());
    let mut rng = Rng::new(57);
    for _ in 0..16 {
        let mut pooled = Collector::new(actor.policy.pooled_by(Pooling::Merge, |a| a));
        let merged = pooled.act(&(), &mut rng).unwrap();
        assert!(merged.info.targets.policy.len() <= 2);
        for d in [
            merged,
            actor.act(&(), &mut rng).unwrap(),
            fixed.act(&(), &mut rng).unwrap(),
        ] {
            let p = d
                .info
                .targets
                .policy
                .iter()
                .filter(|(a, _)| *a == d.action)
                .map(|(_, p)| p)
                .sum::<f64>();
            assert!((p - d.info.probability).abs() < 1e-14);
        }
    }
}

#[test]
fn dense_play_matches_labeled_choices_streams_and_behavior_mass() {
    for weights in [[0., 1., 1.], [1., 0., 3.], [f64::MAX, f64::MAX, 1.]] {
        let info = TrainingTargets::<usize> {
            policy: weights.into_iter().enumerate().collect(),
            value: None,
        };
        for play in [Play::Recommended, Play::Mode, Play::Improved] {
            let mut first = Rng::new(77);
            let mut second = first.clone();
            for _ in 0..32 {
                let action = play.choose(Some(0), &info, &mut first).unwrap();
                let labeled = Decision {
                    action,
                    info: info.clone(),
                };
                let (slot, p) = play.draw_slot(Some(0), &weights, &mut second).unwrap();
                assert_eq!(slot, action);
                assert_eq!(first, second);
                assert_eq!(Some(p), play.slot_probability(slot, &weights, slot));
                for other in [0, 1, 2, usize::MAX] {
                    assert_eq!(
                        play.slot_probability(slot, &weights, other),
                        play.probability(&labeled, &other, |&i| i)
                    );
                }
            }
        }
    }
}

#[test]
fn malformed_dense_rows_do_not_consume_a_draw() {
    let mut rng = Rng::new(1);
    let saved = rng.clone();
    assert_eq!(Play::Recommended.draw_slot(None, &[1.], &mut rng), None);
    assert_eq!(Play::Recommended.draw_slot(Some(2), &[1.], &mut rng), None);
    for play in [Play::Mode, Play::Improved] {
        for weights in [[0., 0.], [-1., 2.], [1., f64::NAN]] {
            assert_eq!(play.draw_slot(Some(0), &weights, &mut rng), None);
        }
        assert_eq!(play.slot_probability(2, &[1., 0.], 1), None);
    }
    assert_eq!(rng, saved);
}

#[test]
fn wide_sampled_rows_project_each_proposal_once_and_group_equal_actions() {
    use std::cell::Cell;
    let physical = |c: &u32| (c % 5).to_string();
    let decision = Decision {
        action: String::from("7"),
        info: TrainingTargets {
            policy: (0..97)
                .map(|i| (i, f64::MAX / f64::from(1 + i % 7)))
                .collect(),
            value: None::<f64>,
        },
    };
    let actions = (0..29)
        .map(|i| ((i * 3) % 8).to_string())
        .collect::<Vec<_>>();
    for queries in [
        &actions[..1],
        &actions[..3],
        &actions[..16],
        &actions[..17],
        &actions[..],
    ] {
        for play in [Play::Recommended, Play::Mode, Play::Improved] {
            let count = Cell::new(0);
            let row = play.projected(&decision, queries, |c| {
                count.set(count.get() + 1);
                physical(c)
            });
            let expected = queries
                .iter()
                .map(|a| play.probability(&decision, a, physical))
                .collect::<Option<Vec<_>>>();
            assert_eq!(row, expected);
            assert_eq!(
                count.get(),
                if play == Play::Improved {
                    decision.info.policy.len()
                } else {
                    0
                }
            );
        }
    }
}

#[test]
fn behavior_rows_match_single_queries_for_tree_sampled_and_direct_policies() {
    use crate::rl::planning::LeafProposal;
    use crate::root::TreePolicy;

    fn check<O>(policy: &impl ActionProbability<O, u8, TrainingTargets<u8>>, obs: &O) {
        let queries = [3, 1, 9, 3, 0];
        for width in [0, 3, 15, 16, 61] {
            for tail in [0., f64::MAX, f64::NAN, -1.] {
                let mut row = TrainingTargets {
                    policy: (0..width)
                        .map(|i| (i % 7, f64::MAX / f64::from(i + 1)))
                        .collect(),
                    value: None,
                };
                row.policy.push((3, tail));
                let decision = Decision {
                    action: 1,
                    info: row,
                };
                for actions in [&queries[..0], &queries[..1], &queries[..2], &queries[..]] {
                    let expected = actions
                        .iter()
                        .map(|a| policy.action_probability(obs, &decision, a))
                        .collect::<Option<Vec<_>>>();
                    assert_eq!(
                        policy.action_probabilities(obs, &decision, actions),
                        expected
                    );
                }
            }
        }
    }

    let obs = Discrete::new((), (0..10).collect::<Vec<u8>>());
    for selection in [Selection::Mode, Selection::Sample] {
        check(&LeafProposal::new(()).with_selection(selection), &obs);
    }
    let make = || Generator::new(|_: &(), _| 1u8, |_| 0.);
    let step = |_: &(), &a: &u8| Ok::<_, ()>(Step::terminal((), f64::from(a)));
    let mut sampled = SampledPlanner::sweep(|s, a, _: &mut Rng| step(s, a), make(), 8);
    let mut fixed = Planner::new(Candidates::new(NonZeroU16::MIN, step, make()), 8);
    let mut planner = Planner::new(ActionValues::new(|_: &(), a: u8| f64::from(a)), 8);
    for play in [Play::Recommended, Play::Mode, Play::Improved] {
        sampled.play = play;
        fixed.play = play;
        planner.play = play;
        check(&sampled, &());
        check(&sampled.pooled_by(Pooling::Merge, |a| a), &());
        check(&fixed.proposed(), &());
        check(
            &planner.recurrent().with_tree_policy(TreePolicy::PREDICTED),
            &obs,
        );
    }
}
