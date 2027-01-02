//! Compare fixed fits against the incremental Burn learner.
use super::_fits::check_fit;
use super::*;

#[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
#[test]
fn recorded_fit_restarts_adam_and_restores_the_delayed_target_on_every_run() -> Result<(), Error> {
    use super::super::profile::{FixedReplay, Replay};
    let d = device();
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let mut a = row();
    a.observation.state = vec![0.25, -0.5, 1.3];
    a.next.observation.state = vec![0.9, 1.25, 0.8];
    let mut b = a.clone();
    b.observation.state = vec![0.9, 1.25, 0.8];
    b.action = 1;
    b.next = Step::terminal(Discrete::new(vec![], []), -1.25);
    for rule in [Rule::Dqn, Rule::Double] {
        let cfg = DqnConfig {
            rule,
            sync_every: 2,
            ..DqnConfig::default()
        };
        let model = Mlp::new(3, 7, 3, &d, 21)?;
        let initial = model.export()?;
        let mut agent = Dqn::new(model, &d, cfg)?;
        let batches = vec![
            agent.prepare_with_rule(&[&a, &b, &a], RootRule::Argmax)?,
            agent.prepare_returns(&[&a], &[-1.5])?,
            agent.prepare_with_rule(&[&b, &a], RootRule::Argmax)?,
        ];
        let expected = batches
            .iter()
            .map(|batch| agent.update_prepared(batch))
            .collect::<Result<Vec<_>, _>>()?;
        assert_ne!(agent.target().export()?, initial);
        assert_ne!(agent.target().export()?, agent.model().export()?);
        let mut run = FixedReplay::record(&initial, &d, cfg, batches)?;
        assert_eq!(run.weights(), Err(Error::Output));
        assert_eq!(run.target_weights(), Err(Error::Output));
        for _ in 0..3 {
            check_fit(
                &run.fit()?,
                &run.weights()?,
                &run.target_weights()?,
                &expected,
                &agent,
            )?;
        }
    }
    Ok(())
}

#[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
#[test]
fn recorded_priors_reuse_weights_but_refresh_selector_predictions() -> Result<(), Error> {
    use super::super::profile::{FixedReplay, Replay};
    use arbolearn::rl::control::ActionPrior;
    use arbolearn::root::{PriorUpdate, PriorValue};
    let d = device();
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let cfg = DqnConfig {
        sync_every: 2,
        rule: Rule::Double,
        ..Default::default()
    };
    let model = Mlp::new(1, 7, 3, &d, 55)?;
    let initial = model.export()?;
    let mut agent = Dqn::new(model, &d, cfg)?;
    let a = row();
    let mut b = row();
    b.next.observation.actions = vec![0, 1, 2];
    b.next.observation.state[0] = -1.25;
    let prepare = |update| {
        let rule = ActionPrior::new(update, |_: &Discrete<Vec<f32>, usize>, id: &usize| {
            *id as f64
        });
        agent.prepare_with_rule(&[&a, &b], rule)
    };
    for update in [
        PriorUpdate::new(1.).with_max_kl(0.1),
        PriorUpdate::reverse_kl(1.),
    ] {
        let batch = prepare(update)?;
        #[cfg(all(feature = "cube-adam", feature = "cube-loss"))]
        {
            use crate::{CudaUpdate, PrepareCudaUpdate};
            let mut reference = Dqn::new(Mlp::from_weights(&initial, &d)?, &d, cfg)?;
            let mut step = agent.prepare_cuda_update(&batch)?;
            let mut actual = agent.clone();
            let update = step.update(&mut actual, &batch, cfg.learning_rate)?;
            check_fit(
                &[update],
                &actual.model().export()?,
                &actual.target().export()?,
                &[reference.update_prepared(&batch)?],
                &reference,
            )?;
        }
        assert!(matches!(
            FixedReplay::record(&initial, &d, cfg, vec![batch]),
            Err(Error::Cuda("capturing a host prior projection"))
        ));
    }
    let tilt = PriorUpdate::new(0.5).with_value(PriorValue::Soft);
    let batches = vec![
        prepare(tilt)?,
        prepare(PriorUpdate::new(0.))?,
        prepare(tilt)?,
    ];
    let expected = agent.fit_prepared(&batches)?;
    let mut recorded = FixedReplay::record(&initial, &d, cfg, batches)?;
    for _ in 0..3 {
        check_fit(
            &recorded.fit()?,
            &recorded.weights()?,
            &recorded.target_weights()?,
            &expected,
            &agent,
        )?;
    }
    Ok(())
}

#[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
#[test]
fn recording_requires_replay_from_the_same_thread() -> Result<(), Error> {
    use super::super::profile::FixedReplay;
    let d = device();
    let cfg = DqnConfig::default();
    let model = Mlp::new(1, 5, 3, &d, 55)?;
    let initial = model.export()?;
    let agent = Dqn::new(model, &d, cfg)?;
    let batch = agent.prepare_returns(&[&row()], &[1.])?;
    let other = cubecl_environment::stream::StreamId::allocate();
    if other != cubecl_environment::stream::StreamId::current() {
        other.executes(|| {
            assert_eq!(
                batch.check_recording(),
                Err(Error::Cuda("capturing replay prepared on another stream"))
            );
        });
        batch.check_recording()?;
    }
    // Reject the foreign stream before opening a capture on the second thread.
    std::thread::spawn(move || {
        assert!(matches!(
            FixedReplay::record(&initial, &d, cfg, vec![batch]),
            Err(Error::Cuda("capturing replay prepared on another thread"))
        ));
    })
    .join()
    .unwrap();
    Ok(())
}
