//! The same parameter can feed many branches but must appear only once in the module tree.
use super::*;

#[test]
fn a_standalone_policy_checks_declared_and_actual_shapes() -> Result<(), Error> {
    #[derive(Module, Debug)]
    struct Identity {
        #[module(skip)]
        inputs: usize,
        #[module(skip)]
        outputs: usize,
    }
    impl Network for Identity {
        fn inputs(&self) -> usize {
            self.inputs
        }
        fn outputs(&self) -> usize {
            self.outputs
        }
        fn forward(&self, input: Tensor<2>) -> Tensor<2> {
            assert!(!input.is_autodiff());
            input
        }
    }

    let d = device().autodiff();
    let build =
        |inputs, outputs| QPolicy::from_model(Identity { inputs, outputs }, &d, RootRule::Argmax);
    for bad in [0, i32::MAX as usize + 1, usize::MAX] {
        assert_eq!(build(bad, 2).err(), Some(Error::Dimensions));
        assert_eq!(build(2, bad).err(), Some(Error::Dimensions));
    }
    let view = Discrete::new([1., 1.], [1, 0]);
    assert_eq!(build(2, 3)?.values(&[&view]), Err(Error::Output));
    let mut policy = build(2, 2)?;
    assert_eq!(policy.act(&view, &mut Rng::new(7))?.action, 1);
    assert_eq!(
        policy.values(&[&Discrete::new([1., 1.], [0, 0])]),
        Err(Error::Control(DataError::DuplicateAction))
    );
    assert_eq!(
        policy.values(&[&Discrete::new([1., 1.], [2])]),
        Err(Error::ActionSlot)
    );
    Ok(())
}

#[derive(Module, Debug)]
struct Branches {
    first: Scores,
    second: Option<Scores>,
}

impl Network for Branches {
    fn inputs(&self) -> usize {
        1
    }
    fn outputs(&self) -> usize {
        3
    }
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        if !x.is_autodiff() {
            assert!(!self.first.weights.val().is_autodiff());
        }
        let second = self.second.as_ref().unwrap_or(&self.first);
        self.first.forward(x.clone()) + second.forward(x)
    }
}

#[test]
fn sharing_one_weight_is_valid_but_registering_it_twice_is_not() -> Result<(), Error> {
    let device = device();
    let first = Scores::new(&device, [1.; 3]);
    let model = |second| Branches {
        first: first.clone(),
        second,
    };
    assert!(matches!(
        QPolicy::from_model(model(Some(first.clone())), &device, RootRule::Argmax),
        Err(Error::DuplicateParameter)
    ));
    let make = |second| Dqn::new(model(second), &device, DqnConfig::default());
    assert!(matches!(
        make(Some(first.clone())),
        Err(Error::DuplicateParameter)
    ));
    let mut shared = make(None)?;
    let mut independent = make(Some(Scores::new(&device, [1.; 3])))?;
    let frozen = QPolicy::from_model(shared.model().clone(), &device, RootRule::Argmax)?;
    let batch = shared.prepare_returns(&[&row()], &[0.])?;
    assert_eq!(
        shared.update_prepared(&batch)?,
        independent.update_prepared(&batch)?
    );
    let separate = independent.model();
    let updated = read(separate.first.weights.val())?;
    assert_eq!(
        updated,
        read(separate.second.as_ref().unwrap().weights.val())?
    );
    assert!(updated[2] < 1.);
    assert!(read(shared.model().first.weights.val())?[2] < 1.);
    assert_eq!(frozen.values(&[&row().observation])?, [vec![2., 2.]]);
    Ok(())
}

// A common custom-layer bug wraps an inference-only singleton result in a new tracked leaf. Its loss has a tape but no route to the model.
#[derive(Module, Debug)]
struct DetachedSingleton {
    inner: Scores,
}

impl Network for DetachedSingleton {
    fn inputs(&self) -> usize {
        self.inner.inputs()
    }

    fn outputs(&self) -> usize {
        self.inner.outputs()
    }

    fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        let scores = self.inner.forward(input);
        if scores.is_autodiff() && scores.dims() == [1, 3] {
            scores.detach().require_grad()
        } else {
            scores
        }
    }
}

#[test]
fn disconnected_losses_cannot_advance_adam_or_target_copies() -> Result<(), Error> {
    let d = device();
    for shards in [1, 2] {
        let make = || {
            let model = DetachedSingleton {
                inner: Scores::new(&d, [0.; 3]),
            };
            let config = DqnConfig {
                sync_every: 2,
                ..Default::default()
            };
            let mut learner = Dqn::new(model, &d, config)?;
            if shards == 2 {
                learner.set_replicas(std::slice::from_ref(&d));
            }
            Ok::<_, Error>(learner)
        };
        let mut agent = make()?;
        let mut reference = make()?;
        let item = row();
        let batch = |n, target| agent.prepare_returns(&vec![&item; n], &vec![target; n]);
        let broken = batch(shards, 1.)?;
        let zero = batch(2 * shards, 0.)?;
        let active = batch(2 * shards, 1.)?;

        // A connected derivative of zero is a valid optimizer step.
        assert_eq!(
            agent.update_prepared(&zero)?,
            reference.update_prepared(&zero)?
        );
        assert_eq!(agent.update_prepared(&broken), Err(Error::NoGradient));
        assert_eq!(
            agent.fit_prepared([&active, &broken]),
            Err(Error::NoGradient)
        );
        assert_eq!(agent.updates(), 1);
        let weights = |m: &DetachedSingleton| read(m.inner.weights.val());
        assert_eq!(weights(agent.model())?, weights(reference.model())?);
        assert_eq!(weights(agent.target())?, weights(reference.target())?);
        let retry = agent.update_prepared(&active)?;
        assert!(retry.synced && retry.step == 2);
        assert_eq!(retry, reference.update_prepared(&active)?);
        assert_eq!(weights(agent.model())?, weights(reference.model())?);
        assert_eq!(weights(agent.target())?, weights(reference.target())?);
    }
    Ok(())
}

#[derive(Module, Debug)]
struct WideOutput {
    model: Scores,
}

impl Network for WideOutput {
    fn inputs(&self) -> usize {
        1
    }
    fn outputs(&self) -> usize {
        3
    }
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        self.model.forward(x).cast(burn::backend::DType::F64)
    }
}

#[test]
fn unexpected_precision_fails_before_mixing_model_scores_with_labels() -> Result<(), Error> {
    let device = device();
    let model = WideOutput {
        model: Scores::new(&device, [1.; 3]),
    };
    let direct = QPolicy::from_model(model.clone(), &device, EpsilonGreedy::UNIFORM)?;
    let mut agent = Dqn::new(model, &device, DqnConfig::default())?;
    let batch = agent.prepare_returns(&[&row()], &[0.])?;
    let obs = row().observation;
    assert_eq!(direct.values(&[&obs]), Err(Error::Output));
    assert_eq!(
        agent.policy(EpsilonGreedy::UNIFORM).values(&[&obs]),
        Err(Error::Output)
    );
    assert_eq!(agent.update_prepared(&batch), Err(Error::Output));
    assert_eq!(agent.fit_prepared([&batch]), Err(Error::Output));
    assert_eq!(agent.updates(), 0);
    Ok(())
}

#[test]
fn reuse_only_predictions_from_an_immediately_preceding_sync_in_the_same_fit() -> Result<(), Error>
{
    use std::sync::atomic::Ordering;
    let dev = device();
    for rule in [Rule::Double, Rule::Dqn] {
        for sync_every in [1, 2, 4, 12] {
            let make = || -> Result<_, Error> {
                let model = Scores::new(&dev, [0., 4., -2.]);
                let mut agent = Dqn::new(
                    model,
                    &dev,
                    DqnConfig {
                        rule,
                        sync_every,
                        ..DqnConfig::default()
                    },
                )?;
                // The clock alone suggests equal networks here. Simulate an independently supplied target with the opposite ranking.
                agent.target = Scores::new(&dev, [0., -1., 3.]);
                agent.target.evaluated = agent.online.evaluated.clone();
                Ok(agent)
            };
            let mut grouped = make()?;
            let mut sequential = make()?;
            let counter = grouped.online.evaluated.clone();
            let live = grouped.prepare_with_rule(&[&row()], RootRule::Argmax)?;
            let fixed = grouped.prepare_returns(&[&row()], &[1.5])?;
            let uniform = grouped.prepare_with_rule(&[&row()], RootRule::Visits)?;
            let mut seen = 0u64;
            for _ in 0..2 {
                let batches = [&live, &fixed, &live, &uniform, &live, &live];
                let before = counter.load(Ordering::Relaxed);
                let got = grouped.fit_prepared(batches)?;
                let expected = batches
                    .into_iter()
                    .map(|b| sequential.update_prepared(b))
                    .collect::<Result<Vec<_>, _>>()?;
                assert_eq!(got, expected);
                let extra = if rule == Rule::Double {
                    [0, 2, 4, 5]
                        .into_iter()
                        .filter(|&i| i == 0 || !(seen + i).is_multiple_of(sync_every))
                        .count()
                } else {
                    0
                };
                // One online call for each loss, one target call for every live successor, and a selector only when scores differ.
                assert_eq!(counter.load(Ordering::Relaxed) - before, 6 + 5 + extra);
                seen += 6;
            }
        }
    }
    Ok(())
}

#[test]
fn learners_reject_non_finite_weights_even_in_unused_or_frozen_slots() {
    use crate::ppo::{CategoricalPpo, Ppo, PpoConfig};

    let d = device();
    let model = |bad| Scores::new(&d, [1., 0., bad]);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for net in [model(bad), model(bad).freeze()] {
            let calls = net.evaluated.clone();
            assert!(matches!(
                QPolicy::from_model(net.clone(), &d, RootRule::Argmax),
                Err(Error::NonFiniteLoss)
            ));
            assert!(matches!(
                Dqn::new(net.clone(), &d, DqnConfig::default()),
                Err(Error::NonFiniteLoss)
            ));
            assert!(matches!(
                Ppo::<_, 2>::new(net.clone(), &d, PpoConfig::default()),
                Err(Error::NonFiniteLoss)
            ));
            assert!(matches!(
                CategoricalPpo::new(net.clone(), &d, PpoConfig::default()),
                Err(Error::NonFiniteLoss)
            ));
            #[cfg(feature = "search")]
            assert!(matches!(
                crate::planning::PolicyValue::indexed(net, 1, &d, 0.001),
                Err(Error::NonFiniteLoss)
            ));
            assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 0);
        }
    }
}
