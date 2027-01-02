use super::*;
use crate::MlpWeights;

fn close(x: f64, y: f64) {
    assert!(
        (x - y).abs() <= 2e-5 * (1. + y.abs()),
        "got {x}, expected {y}"
    );
}

fn check_weights(actual: &MlpWeights, expected: &MlpWeights) {
    assert_eq!(actual.data.len(), expected.data.len());
    for (&a, &b) in actual.data.iter().zip(&expected.data) {
        close(a, b);
    }
}

pub(super) fn check_fit(
    updates: &[Update],
    online: &MlpWeights,
    target: &MlpWeights,
    reference: &[Update],
    agent: &Dqn<Mlp>,
) -> Result<(), Error> {
    assert_eq!(updates.len(), reference.len());
    for (actual, expected) in updates.iter().zip(reference) {
        assert_eq!(
            (actual.step, actual.synced),
            (expected.step, expected.synced)
        );
        close(f64::from(actual.loss), f64::from(expected.loss));
    }
    check_weights(online, &agent.model().export()?);
    check_weights(target, &agent.target().export()?);
    Ok(())
}

#[cfg(all(feature = "cuda-graph", feature = "cube-loss", feature = "cube-adam",))]
#[test]
fn gradient_replay_refreshes_weights_actions_and_labels_across_a_rejected_step() -> Result<(), Error>
{
    use crate::{CudaUpdate, PrepareCudaUpdate};
    let d = device();
    let model = Mlp::new(3, 7, 3, &d, 21)?;
    let mut a = row();
    a.observation.state = vec![0.25, -0.5, 1.3];
    a.next.observation.state = vec![0.9, 1.25, 0.8];
    let mut b = a.clone();
    b.observation.state = vec![0.9, 1.25, 0.8];
    b.action = 1;
    b.next = Step::terminal(Discrete::new(vec![], []), -1.25);
    let mut large = a.clone();
    large.observation.state = vec![1e24; 3];
    let mut opposite = large.clone();
    opposite.observation.state = vec![-1e24; 3];
    // Neither the example nor its learner has to outlive the graph.
    let mut run = {
        let sample = Dqn::new(model.clone(), &d, DqnConfig::default())?;
        let layout = sample.prepare_returns(&[&a, &a, &a], &[0.; 3])?;
        if !crate::_cube::eager_cuda(&d) {
            assert!(matches!(
                sample.prepare_cuda_update(&layout),
                Err(Error::Cuda(_))
            ));
            return Ok(());
        }
        let graph = sample.prepare_cuda_update(&layout)?;
        assert_eq!(sample.updates(), 0);
        graph
    };
    for rule in [Rule::Double, Rule::Dqn] {
        let cfg = DqnConfig {
            rule,
            sync_every: 2,
            ..DqnConfig::default()
        };
        // Independent identifiers, including after a complete reset of Adam.
        let mut actual = Dqn::new(model.clone(), &d, cfg)?;
        let mut expected = Dqn::new(Mlp::from_weights(&model.export()?, &d)?, &d, cfg)?;
        let initial = actual.model().clone();
        let before = initial.export()?;
        let short = expected.prepare_returns(&[&a], &[1.])?;
        assert_eq!(
            run.update(&mut actual, &short, 0.01),
            Err(Error::Dimensions)
        );
        let bad = expected.prepare_returns(&[&large, &large, &opposite], &[0.; 3])?;
        let batch = expected.prepare_with_rule(&[&a, &b, &a], RootRule::Argmax)?;
        let other = cubecl_environment::stream::StreamId::allocate();
        let fresh = other.executes(|| expected.prepare_returns(&[&b, &a, &b], &[-0.5, 2., 1.5]))?;
        actual.updates = u64::MAX;
        assert_eq!(
            run.update(&mut actual, &batch, 0.01),
            Err(Error::InvalidInterval)
        );
        assert_eq!(actual.updates, u64::MAX);
        actual.updates = 0;
        for next in [&batch, &fresh, &fresh, &batch, &fresh] {
            let rate = 0.002 / (actual.updates() + 1) as f64;
            assert_eq!(
                run.update(&mut actual, next, f64::NAN),
                Err(Error::InvalidRate)
            );
            let update = if actual.updates() == 2 {
                actual.at_rate(rate).prepared(next)?
            } else {
                run.update(&mut actual, next, rate)?
            };
            let reference = expected.at_rate(rate).prepared(next)?;
            check_fit(
                &[update],
                &actual.model().export()?,
                &actual.target().export()?,
                &[reference],
                &expected,
            )?;
            if update.step == 1 {
                // A later gradient failure must undo the first staged target sync.
                assert_eq!(
                    run.fit(&mut actual, &[(&fresh, rate), (&bad, rate), (&batch, rate)]),
                    Err(Error::NonFiniteLoss)
                );
                // Each rejected MLP update still stages four new roots.
                // Cross a collection boundary and then retry the good data.
                for _ in 0..64 {
                    assert_eq!(
                        run.update(&mut actual, &bad, rate),
                        Err(Error::NonFiniteLoss)
                    );
                }
                assert_eq!(actual.updates(), 1);
                check_weights(&actual.model().export()?, &expected.model().export()?);
                check_weights(&actual.target().export()?, &before);
            }
            assert_eq!(initial.export()?, before);
        }
        // The next eager update checks whether retained moments still alias the last graph's gradients.
        let test = actual.update_prepared(&short)?;
        let reference = expected.update_prepared(&short)?;
        check_fit(
            &[test],
            &actual.model().export()?,
            &actual.target().export()?,
            &[reference],
            &expected,
        )?;
    }
    Ok(())
}

#[cfg(all(feature = "cuda-graph", feature = "cube-loss", feature = "cube-adam"))]
#[test]
fn grouped_cuda_updates_preserve_live_targets_rates_and_moments() -> Result<(), Error> {
    use crate::{CudaUpdate, PrepareCudaUpdate};
    let d = device();
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    // Two updates lower the bias for action 2 below action 1. Skipping the target copy keeps action 2 best in the target.
    let weights = MlpWeights {
        inputs: 1,
        hidden: 1,
        outputs: 3,
        data: vec![0., 0., 0., 0., 0., 0., 0., 0.1],
    };
    let cfg = DqnConfig {
        rule: Rule::Double,
        sync_every: 2,
        ..DqnConfig::default()
    };
    let mut actual = Dqn::new(Mlp::from_weights(&weights, &d)?, &d, cfg)?;
    let mut expected = actual.clone();
    let sample = row();
    let fixed = actual.prepare_returns(&[&sample], &[-1.])?;
    let live = actual.prepare_with_rule(&[&sample], RootRule::Argmax)?;
    let long = actual.prepare_returns(&[&sample, &sample], &[0., 0.])?;
    let mut run = actual.prepare_cuda_update(&fixed)?;
    let first_live = (&live, 0.1);
    let steps = [first_live, (&fixed, 0.03), (&live, 0.002)];
    assert_eq!(run.fit(&mut actual, &[]), Err(Error::EmptyBatch));
    actual.updates = u64::MAX - 2;
    assert_eq!(run.fit(&mut actual, &steps), Err(Error::InvalidInterval));
    assert_eq!(actual.updates(), u64::MAX - 2);
    actual.updates = 0;
    let first = run.fit(&mut actual, &[(&fixed, 0.3)])?;
    assert_eq!(first, [expected.at_rate(0.3).prepared(&fixed)?]);
    for agent in [&mut actual, &mut expected] {
        agent
            .at_rate(0.2)
            .with_target_sync(false)
            .prepared(&fixed)?;
    }
    assert_eq!(
        run.fit(&mut actual, &[first_live, (&fixed, f64::NAN)]),
        Err(Error::InvalidRate)
    );
    assert_eq!(
        run.fit(&mut actual, &[first_live, (&long, 0.2)]),
        Err(Error::Dimensions)
    );
    assert_eq!(actual.updates(), 2);
    let reports = run.fit(&mut actual, &steps)?;
    let reference = steps
        .iter()
        .map(|&(batch, rate)| expected.at_rate(rate).prepared(batch))
        .collect::<Result<Vec<_>, _>>()?;
    check_fit(
        &reports,
        &actual.model().export()?,
        &actual.target().export()?,
        &reference,
        &expected,
    )?;
    // A subsequent ordinary update observes the committed Adam moments.
    let next = actual.update_prepared(&live)?;
    let reference = expected.update_prepared(&live)?;
    check_fit(
        &[next],
        &actual.model().export()?,
        &actual.target().export()?,
        &[reference],
        &expected,
    )
}
