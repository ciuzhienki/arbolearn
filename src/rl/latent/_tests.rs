use super::*;
use crate::rl::{Env, Step};

fn model() -> Weights {
    let shape = Shape::new(1, 1, 2).unwrap();
    Weights::new(
        shape,
        vec![
            0.5, 1., -1., 1., 0.5, 0., 1., -1., 1., 0., -1., 1., 2., 0., 1., 0., 0., 0., 0., 0.,
            -0.5, 0.5, 0., 0.,
        ],
    )
    .unwrap()
}

#[test]
fn real_and_simulated_inputs_use_separate_updates() {
    let m = model();
    let h = m.encode(&[0.5], None).unwrap();
    let x = h.hidden()[0];
    // Constant folding and a runtime tanh can differ by a float32 rounding unit.
    assert!((f64::from(x) - 0.5_f64.tanh()).abs() < f64::from(f32::EPSILON));
    assert_eq!(h.value(), f64::from(2. * x));
    assert_eq!(h.outcome(0), Ok((-0.5, 0.5)));
    assert_eq!(h.outcome(1), Ok((f64::from(x + 0.5), 0.5)));
    let imagined = m.imagine(&h, 0).unwrap();
    let z = f64::from(x);
    assert!((f64::from(imagined.hidden()[0]) - (z - 1.).tanh()).abs() < f64::from(f32::EPSILON));
    let real = m.encode(&[0.25], Some((&h, 0, 2.))).unwrap();
    assert!(
        (f64::from(real.hidden()[0]) - (0.5 * z + 0.25).tanh()).abs() < f64::from(f32::EPSILON)
    );
    for (slots, action) in [(vec![0], 0), (vec![0, 1], 1), (vec![1, 0], 1)] {
        let choice = Greedy
            .act(&Discrete::new(h.clone(), slots), &mut Rng::new(1))
            .unwrap();
        assert_eq!(choice.action, action);
    }
}

#[test]
fn check_dimensions_and_unsupported_actions() {
    let m = model();
    assert_eq!(m.parameters().len(), m.shape().parameters());
    assert_eq!(Shape::new(0, 1, 1), Err(Error::Dimensions));
    assert_eq!(Shape::new(1, 1, usize::MAX), Err(Error::Dimensions));
    assert_eq!(Shape::new(1, 1 << 20, 1), Err(Error::Dimensions));
    assert_eq!(
        Weights::new(m.shape(), vec![]).unwrap_err(),
        Error::Dimensions
    );
    assert_eq!(
        Weights::new(m.shape(), vec![f32::NAN; m.shape().parameters()]).unwrap_err(),
        Error::NonFinite
    );
    let s = m.encode(&[0.], None).unwrap();
    for invalid in [vec![], vec![2], vec![0, 0], vec![1, 0, 1]] {
        assert_eq!(s.policy(&invalid), Err(Error::Action));
    }
    assert_eq!(m.encode(&[], None), Err(Error::Dimensions));
    assert_eq!(m.encode(&[f32::NAN], None), Err(Error::NonFinite));
    assert_eq!(m.encode(&[1.], Some((&s, 2, 0.))), Err(Error::Action));
    assert_eq!(
        m.encode(&[1.], Some((&s, 1, f64::MAX))),
        Err(Error::NonFinite)
    );
    assert_eq!(m.imagine(&s, 2), Err(Error::Action));
    assert_eq!(s.outcome(2), Err(Error::Action));
}

struct Frame;
impl Env for Frame {
    type Observation = Discrete<[f32; 1], usize>;
    type Action = usize;
    type Reward = f64;
    type Error = ();
    fn reset(&mut self, _: &mut Rng) -> Result<Self::Observation, ()> {
        Ok(Discrete::new([1.], [0, 1]))
    }
    fn step(&mut self, action: &usize, _: &mut Rng) -> Result<Step<Self::Observation>, ()> {
        if *action > 1 {
            return Err(());
        }
        Ok(Step::terminal(Discrete::new([0.], []), 2.))
    }
}

#[test]
fn encoded_environment_resets_at_boundaries_and_after_errors() {
    let m = model();
    let mut rng = Rng::new(39);
    let mut env = m.environment(Frame);
    let initial = env.reset(&mut rng).unwrap();
    let end = env.step(&1, &mut rng).unwrap();
    assert_eq!(
        end.observation.state,
        m.encode(&[0.], Some((&initial.state, 1, 2.))).unwrap()
    );
    assert_eq!(env.step(&1, &mut rng), Err(ObservationError::ResetRequired));
    assert_eq!(env.reset(&mut rng).unwrap(), initial);
    assert_eq!(
        env.step(&2, &mut rng),
        Err(ObservationError::Environment(()))
    );
    assert_eq!(env.step(&0, &mut rng), Err(ObservationError::ResetRequired));
}

#[cfg(feature = "search")]
#[test]
fn one_step_and_tree_share_the_learned_backup() {
    use crate::rl::planning::{OneStep, Planner};
    use crate::search::Noise;
    use std::num::NonZeroU32;
    let m = model();
    assert!(m.model(-0.1).is_err());
    let state = m.encode(&[0.], None).unwrap();
    let root = Discrete::new(state, [0, 1]);
    let mut model = m.model(0.8).unwrap();
    let mut rng = Rng::new(42);
    let decision = OneStep::new(&mut model).act(&root, &mut rng).unwrap();
    assert_eq!(decision.action, 1);
    let value = 0.5 + 0.4 * f64::from(2. * 1.0_f32.tanh());
    assert_eq!(decision.info.values, vec![(0, -value), (1, value)]);
    let mut planner = Planner::new(model, 8);
    planner.spec.noise = Noise::Zero;
    let selected = planner
        .recurrent()
        .with_horizon(NonZeroU32::MIN)
        .act(&root, &mut rng)
        .unwrap();
    assert_eq!(selected.action, 1);
    let mut immediate = m.model(0.).unwrap();
    let decision = OneStep::new(&mut immediate).act(&root, &mut rng).unwrap();
    assert_eq!(decision.info.values, vec![(0, -0.5), (1, 0.5)]);
}

#[test]
fn gate_preserves_information_and_changed_weights_invalidate_the_state() {
    let shape = Shape::gated(1, 1, 2).unwrap();
    assert_eq!(shape.layers(), [(5, 2), (3, 1), (1, 7)]);
    let mut params = vec![0.; shape.parameters()];
    params[2] = 1.;
    params[11] = 1.;
    let model = Weights::new(shape, params.clone()).unwrap();
    let h = model.encode(&[0.5], None).unwrap();
    let next = model.clone().encode(&[0.], Some((&h, 0, 0.))).unwrap();
    assert!((f64::from(h.hidden()[0]) - 0.5 * 0.5_f64.tanh()).abs() < f64::from(f32::EPSILON));
    assert_eq!(next.hidden(), &[0.5 * h.hidden()[0]]);
    let restored = Weights::new(shape, params).unwrap();
    assert_eq!(restored.imagine(&h, 0), Err(Error::Snapshot));
    assert_eq!(
        restored.encode(&[1.], Some((&h, 0, 0.))),
        Err(Error::Snapshot)
    );
}

#[test]
fn replay_before_search_uses_the_same_prior_and_final_critic() {
    use crate::rl::{
        ActionQuery, PolicyEvaluator, Transition,
        returns::{TraceConfig, bootstrap_returns, reanalyze_vtrace},
    };
    let m = model();
    let obs = Discrete::new(m.encode(&[0.5], None).unwrap(), [0, 1]);
    let end = Discrete::new(m.imagine(&obs.state, 1).unwrap(), []);
    let query = |action| ActionQuery {
        observation: &obs,
        action: Some(action),
        seed: 19,
    };
    let estimates = Prior.evaluate_policy(&[query(&0), query(&1)]).unwrap();
    let greedy = Greedy.evaluate_policy(&[query(&0), query(&1)]).unwrap();
    assert_eq!(greedy[0].probability, 0.);
    assert_eq!(greedy[1].probability, 1.);
    assert!(estimates[0].probability < estimates[1].probability);
    assert!((estimates[0].probability + estimates[1].probability - 1.).abs() < 1e-15);
    assert_eq!(Prior.evaluate_policy(&[query(&2)]), Err(Error::Action));
    let mut rng = Rng::new(7);
    for _ in 0..32 {
        let draw = Prior.act(&obs, &mut rng).unwrap();
        assert_eq!(draw.info, estimates[draw.action]);
    }
    let rows = [Transition {
        observation: obs,
        action: 0,
        next: Step::new(end, 3.),
        info: estimates[0],
    }];
    let cfg = TraceConfig {
        gamma: 0.5,
        ..Default::default()
    };
    let replay = |p: &crate::rl::PolicyEstimate| p.probability;
    let value = 3. + 0.5 * rows[0].next.observation.state.value();
    let on = reanalyze_vtrace(&rows, &mut Prior, cfg, replay).unwrap();
    assert_eq!(on[0].target, value);
    let off = reanalyze_vtrace(&rows, &mut Greedy, cfg, replay).unwrap();
    assert_eq!(off[0].target, estimates[0].value);
    assert_eq!(off[0].advantage, 0.);
    assert_eq!(
        bootstrap_returns([&rows[0].next], &mut Prior, cfg.gamma, 1, None).unwrap(),
        [value]
    );
}

#[cfg(feature = "search")]
#[test]
fn latent_leaf_policy_preserves_the_network_or_uses_the_first_mode() {
    use crate::model::Prediction;
    use crate::rl::planning::{Model, ScoreUse, Scored};
    let weights = model();
    let mut dynamics = weights.model(0.8).unwrap();
    let start = Discrete::new(weights.encode(&[0.5], None).unwrap(), [0, 1]);
    let mut raw = Vec::new();
    dynamics.initial(&[&start], &mut raw);
    let mut same = Vec::new();
    Scored::new(dynamics.clone(), Prior, ScoreUse::Both).initial(&[&start], &mut same);
    let mut greedy = Vec::new();
    Scored::new(dynamics, Greedy, ScoreUse::Both).initial(&[&start], &mut greedy);
    for node in [&same[0], &greedy[0]] {
        assert_eq!(node.value(), raw[0].value());
    }
    let priors = |x: &Prediction<State, usize, f64>| match x {
        Prediction::Decision { priors, .. } => priors.clone(),
        _ => panic!(),
    };
    assert_eq!(priors(&same[0]), priors(&raw[0]));
    assert_eq!(priors(&greedy[0]), [0., 1.]);
}

#[test]
fn batched_encoder_matches_each_real_step_and_reset() {
    let input = [0.375, -1., 0.];
    for h in [1, 31, 32, 33, 64, 128, 257] {
        for gated in [false, true] {
            let shape = if gated {
                Shape::gated(3, h, 5)
            } else {
                Shape::new(3, h, 5)
            }
            .unwrap();
            let data: Vec<_> = (0..shape.parameters())
                .map(|i| ((i * 19 % 83) as f32 - 41.) / 173.)
                .collect();
            let m = Weights::from_slice(shape, &data).unwrap();
            let initial = m.encode(&input, None).unwrap();
            let mut states = vec![initial; 19];
            for t in 0..5 {
                let frames: Vec<_> = states
                    .iter()
                    .enumerate()
                    .map(|(i, state)| super::Frame {
                        features: if i % 3 == 0 { &input } else { &[0., 0.7, -0.5] },
                        previous: (i + t != 8).then_some((
                            state,
                            (i + t) % 5,
                            (i as f64 - t as f64) * 0.031,
                        )),
                    })
                    .collect();
                let expected: Vec<_> = frames
                    .iter()
                    .map(|f| m.encode(f.features, f.previous).unwrap())
                    .collect();
                let actual = m.encode_batch(&frames).unwrap();
                for (left, right) in expected.iter().zip(&actual) {
                    assert!(m.owns(right));
                    assert!(
                        left.data
                            .iter()
                            .zip(&right.data[..])
                            .all(|(l, r)| l.to_bits() == r.to_bits())
                    );
                }
                assert_eq!(actual, expected);
                states = actual;
            }
        }
    }
}

#[test]
fn batch_input_errors_leave_the_snapshot_usable() {
    let shape = Shape::gated(1, 32, 2).unwrap();
    let mut params = vec![0.5; shape.parameters()];
    let m = Weights::from_slice(shape, &params).unwrap();
    let state = m.encode(&[0.], None).unwrap();
    let other = Weights::from_slice(shape, &params)
        .unwrap()
        .encode(&[1.], None)
        .unwrap();
    params[0] = f32::NAN;
    assert_eq!(
        Weights::from_slice(shape, &params).unwrap_err(),
        Error::NonFinite
    );
    assert_eq!(
        Weights::from_slice(shape, &[]).unwrap_err(),
        Error::Dimensions
    );
    let frame = super::Frame {
        features: &[0.25],
        previous: Some((&state, 0, 1.)),
    };
    let mut batch = [frame; 9];
    for (invalid, error) in [
        (
            super::Frame {
                features: &[],
                ..frame
            },
            Error::Dimensions,
        ),
        (
            super::Frame {
                features: &[f32::INFINITY],
                ..frame
            },
            Error::NonFinite,
        ),
        (
            super::Frame {
                previous: Some((&other, 0, 0.)),
                ..frame
            },
            Error::Snapshot,
        ),
        (
            super::Frame {
                previous: Some((&state, 2, 0.)),
                ..frame
            },
            Error::Action,
        ),
        (
            super::Frame {
                previous: Some((&state, 0, f64::MAX)),
                ..frame
            },
            Error::NonFinite,
        ),
    ] {
        batch[6] = invalid;
        assert_eq!(m.encode_batch(&batch), Err(error));
    }
    assert_eq!(m.encode_batch(&[]), Ok(vec![]));
    assert_eq!(
        m.encode_batch(&[frame; 8]),
        Ok(vec![m.encode(frame.features, frame.previous).unwrap(); 8])
    );
}

#[test]
fn greedy_uses_the_logit_order_across_a_softmax_rounding_boundary() {
    use crate::rl::{ActionQuery, PolicyEvaluator};
    let weights = model();
    let mut state = weights.encode(&[0.5], None).unwrap();
    let start = state.shape.hidden;
    Arc::make_mut(&mut state.data)[start..start + 2].copy_from_slice(&[0., 1e-8]);
    let obs = Discrete::new(state, [0, 1]);
    assert_eq!(obs.state.policy(&obs.actions).unwrap(), [0.5, 0.5]);
    assert_eq!(Greedy.act(&obs, &mut Rng::new(7)).unwrap().action, 1);
    let query = ActionQuery {
        observation: &obs,
        action: Some(&1),
        seed: 7,
    };
    assert_eq!(Greedy.evaluate_policy(&[query]).unwrap()[0].probability, 1.);
    #[cfg(feature = "search")]
    {
        use crate::model::Prediction;
        use crate::rl::planning::{Model, ScoreUse, Scored};
        let mut tree = Scored::new(weights.model(0.8).unwrap(), Greedy, ScoreUse::Both);
        let mut raw = Vec::new();
        tree.initial(&[&obs], &mut raw);
        let Prediction::Decision { priors, .. } = &raw[0] else {
            panic!()
        };
        assert_eq!(priors, &[0., 1.]);
    }
}

#[test]
fn greedy_checks_the_entire_legal_list_and_preserves_true_ties() {
    let shape = Shape::<f64>::new(1, 1, 129).unwrap();
    let model = Weights::new(shape, vec![0.; shape.parameters()]).unwrap();
    let state = model.encode(&[0.], None).unwrap();
    for order in [[128, 63, 64], [63, 64, 128], [64, 128, 63]] {
        let obs = Discrete::new(state.clone(), order);
        assert_eq!(Greedy.act(&obs, &mut Rng::new(7)).unwrap().action, order[0]);
        let invalid = [order[0], order[1], order[0]];
        assert_eq!(state.greedy_slot(&invalid), Err(Error::Action));
        assert_eq!(state.policy(&invalid), Err(Error::Action));
    }
    assert_eq!(state.greedy_slot(&[128, 129]), Err(Error::Action));
    assert_eq!(state.greedy_slot(&[]), Err(Error::Action));
}
