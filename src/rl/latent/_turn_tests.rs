//! Real turns, predicted support and player coordinates through MCTS.
#![allow(clippy::indexing_slicing, clippy::unwrap_used)]

use super::*;
use crate::utility::{GeneralSum, ZeroSum};

fn turn(player: Player) -> Turn<&'static [f32]> {
    Turn {
        player,
        features: &[0.],
    }
}

#[test]
fn multiplayer_feedback_contains_every_reward_and_the_real_actor() {
    type U = GeneralSum<3>;
    let single = Shape::gated(1, 2, 3).unwrap();
    let shape = single.with_utility::<U>().unwrap();
    let mut params = vec![0.; shape.parameters()];
    let [(width, gates), _, (_, outputs)] = shape.layers();
    assert_eq!(shape.layers(), [(12, 4), (5, 2), (2, 24)]);
    let start = width - 6;
    // First coordinate sees old reward 2. Second sees actor 1.
    params[(start + 2) * gates] = 0.5;
    params[(start + 4) * gates + 1] = 1.;
    let bias = &mut params[shape.parameters() - outputs..];
    let heads = shape.heads();
    bias[heads.value].copy_from_slice(&[3., 0., -2.]);
    bias[heads.reward].copy_from_slice(&[1., 2., 3., 4., 5., 6., -1., -3., -4.]);
    bias[heads.actor].copy_from_slice(&[-2., 0., 2.]);
    bias[heads.legal].copy_from_slice(&[-2., 0., 3.]);
    let model = Weights::new(shape, params).unwrap();
    let first = model.encode_turn(turn(0), None).unwrap();
    assert_eq!(first.hidden(), [0., 0.]);
    assert_eq!(first.player(), 0);
    assert_eq!(first.outcome(1), Ok((GeneralSum([4., 5., 6.]), 0.5)));
    assert_eq!(first.outcome(3), Err(Error::Action));
    let step = |r| model.encode_turn(turn(1), Some((&first, 0, GeneralSum([100., 300., r]))));
    let second = step(2.).unwrap();
    assert_eq!(second.player(), 1);
    assert!(second.hidden()[0] > 0.2);
    assert_eq!(second.hidden()[0], second.hidden()[1]);
    let next = model.imagine(&second, 1).unwrap();
    assert_eq!(next.player(), 2);
    assert_eq!(next.predicted_actions(), [1, 2]);
    assert_eq!(next.value(), GeneralSum([3., 0., -2.]));
    assert_eq!(model.encode_turn(turn(3), None), Err(Error::Dimensions));
    assert_eq!(step(f64::MAX), Err(Error::NonFinite));
    let other = Weights::from_slice(shape, model.parameters()).unwrap();
    assert_eq!(other.imagine(&first, 1), Err(Error::Snapshot));
    assert_eq!(
        other.encode_turn(turn(0), Some((&second, 0, U::zero()))),
        Err(Error::Snapshot)
    );
}

fn game() -> Weights<ZeroSum> {
    let shape = Shape::new(1, 1, 3)
        .unwrap()
        .with_utility::<ZeroSum>()
        .unwrap();
    let mut params = vec![0.; shape.parameters()];
    let heads = shape.heads();
    let bias = &mut params[shape.parameters() - heads.legal.end..];
    bias[heads.actor].copy_from_slice(&[1., 0.]);
    bias[heads.value].copy_from_slice(&[3., -1.]);
    bias[heads.reward].copy_from_slice(&[2., -2., 7., -7., -4., 2.]);
    bias[heads.legal].copy_from_slice(&[-3., -1., -1.]);
    Weights::new(shape, params).unwrap()
}

#[test]
fn zero_sum_projects_both_heads_and_empty_support_keeps_one_action() {
    let row = game().encode_turn(turn(1), None).unwrap();
    assert_eq!(row.value(), ZeroSum(2.));
    assert_eq!(row.outcome(2).unwrap().0, ZeroSum(-3.));
    assert_eq!(row.predicted_actions(), [1]);
    assert_eq!(row.policy(&[0, 2]), Ok(vec![0.5, 0.5]));
}

#[cfg(feature = "search")]
#[test]
fn real_root_mask_and_actor_take_priority_in_one_step_and_recurrent_search() {
    use crate::model::{Evaluator, Input, Prediction};
    use crate::rl::planning::{Model, OneStep, Planner};
    use crate::search::Noise;
    use std::num::NonZeroU32;

    let weights = game();
    let mut rng = Rng::new(95);
    for (player, best) in [(1, 2), (0, 0)] {
        let state = weights.encode_turn(turn(player), None).unwrap();
        let root = Discrete::new(state.clone(), [0, 2]);
        let mut model = weights.model(0.9).unwrap();
        let mut first = Vec::new();
        model.initial(&[&root], &mut first);
        let Prediction::Decision {
            player: observed,
            actions,
            ..
        } = &first[0]
        else {
            panic!("missing root decision")
        };
        assert_eq!((*observed, actions.as_slice()), (player, &[0, 2][..]));
        let mut out = Vec::new();
        model.evaluate(
            &[&Input {
                parent: state,
                action: 2,
            }],
            &mut out,
        );
        assert_eq!(out[0].reward, ZeroSum(-3.));
        let Prediction::Decision {
            player: child,
            actions,
            ..
        } = &out[0].child
        else {
            panic!("missing child decision")
        };
        assert_eq!((*child, actions.as_slice()), (0, &[1][..]));
        let one = OneStep::new(&mut model).act(&root, &mut rng).unwrap();
        assert_eq!(one.action, best);
        let mut planner = Planner::new(model, 32);
        planner.spec.noise = Noise::Zero;
        let tree = planner
            .recurrent()
            .with_horizon(NonZeroU32::new(3).unwrap())
            .act(&root, &mut rng)
            .unwrap();
        assert_eq!(tree.action, best);
    }
}

#[test]
fn batched_turns_preserve_actor_feedback_and_policy_coordinates() {
    use crate::rl::{ActionQuery, PolicyEvaluator};
    let shape = Shape::gated(1, 32, 3)
        .unwrap()
        .with_utility::<ZeroSum>()
        .unwrap();
    let parameters = (0..shape.parameters())
        .map(|i| (i % 19) as f32 * 0.009 - 0.08)
        .collect();
    let weights = Weights::new(shape, parameters).unwrap();
    let first = weights.encode_turn(turn(0), None).unwrap();
    let mut frames = std::array::from_fn::<_, 5, _>(|i| {
        let frame = Frame {
            features: &[0.],
            previous: Some((&first, i % 3, ZeroSum(i as f64 - 2.))),
        };
        ((i % 2) as u8, frame)
    });
    let states = weights.encode_turns(&frames).unwrap();
    for (s, &(actor, frame)) in states.iter().zip(&frames) {
        assert_eq!(
            s,
            &weights.encode_turn(turn(actor), frame.previous).unwrap()
        );
        assert_eq!(s.player(), actor);
        let obs = Discrete::new(s.clone(), [0, 2]);
        let [estimate] = Prior
            .evaluate_policy(&[ActionQuery {
                seed: 55,
                observation: &obs,
                action: Some(&2),
            }])
            .unwrap()[..]
        else {
            panic!("missing policy estimate")
        };
        assert_eq!(estimate.value, s.value());
        assert!((estimate.probability - f64::from(s.policy(&[0, 2]).unwrap()[1])).abs() < 1e-6);
    }
    frames[2].0 = 2;
    assert_eq!(weights.encode_turns(&frames), Err(Error::Dimensions));
}

#[test]
fn a_wrapped_environment_passes_real_turns_and_resets_after_termination() {
    use crate::rl::{Env, Step};
    struct Two;
    impl Env for Two {
        type Observation = Discrete<Turn<[f32; 1]>, usize>;
        type Action = usize;
        type Reward = ZeroSum;
        type Error = ();
        fn reset(&mut self, _: &mut Rng) -> Result<Self::Observation, ()> {
            Ok(Discrete::new(
                Turn {
                    player: 1,
                    features: [0.],
                },
                [2],
            ))
        }
        fn step(&mut self, _: &usize, _: &mut Rng) -> Result<Step<Self::Observation, ZeroSum>, ()> {
            Ok(Step::terminal(
                Discrete::new(
                    Turn {
                        player: 0,
                        features: [1.],
                    },
                    [],
                ),
                ZeroSum(-1.),
            ))
        }
    }
    let mut env = game().turn_environment(Two);
    let mut rng = Rng::new(152);
    let first = env.reset(&mut rng).unwrap();
    assert_eq!(first.state.player(), 1);
    assert_eq!(Greedy.act(&first, &mut rng).unwrap().action, 2);
    assert_eq!(Prior.act(&first, &mut rng).unwrap().info.value, ZeroSum(2.));
    let end = env.step(&2, &mut rng).unwrap();
    assert_eq!(end.reward, ZeroSum(-1.));
    assert_eq!(end.observation.state.player(), 0);
    assert_eq!(env.step(&2, &mut rng), Err(ObservationError::ResetRequired));
    assert_eq!(env.reset(&mut rng).unwrap(), first);
}
