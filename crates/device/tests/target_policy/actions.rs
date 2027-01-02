//! A recording stores observations. Every scan reads the current policy and critic.

use super::{Error, Rule};
use arbolearn_device::{RootReadout, TraceSteps};

fn inputs(behavior: Option<&[f64]>) -> TraceSteps<'_> {
    TraceSteps {
        lanes: 2,
        rewards: &[1., 3., -2., 5., 7., -11.],
        discounts: &[0.5, 0., 0.75, 1., 0., 0.5],
        successors: Some(&[0, u32::MAX, 1, 1, u32::MAX, 0]),
        next_actions: &[0, i32::MIN, -1, 1],
        behavior,
    }
}

const Q: &[f64] = &[2., 6., 4., 3.];
const RULES: [Rule; 3] = [Rule::GREEDY, Rule::EpsilonGreedy(1.), Rule::GREEDY];

#[test]
fn frozen_actions_recheck_masks_and_respect_closed_edges() -> Result<(), Error> {
    for mu in [None, Some([0.75, f64::NAN, f64::NAN, 0.5].as_slice())] {
        let steps = inputs(mu);
        let before = RootReadout::new(2, Q, Rule::GREEDY).prepare()?;
        let saved = before.record_actions(steps)?;
        assert_eq!(saved.shape(), (3, 2));
        assert_eq!(saved.as_steps().behavior.is_some(), mu.is_some());
        assert!(matches!(
            before.record_actions(TraceSteps {
                behavior: Some(&[]),
                ..steps
            }),
            Err(Error::Dimensions)
        ));
        drop(before);
        for rule in RULES {
            let new = RootReadout::new(2, Q, rule).prepare()?;
            let expected = new.traces(steps, 1)?.run(0.5, 0.5)?;
            assert_eq!(new.action_returns(saved.as_steps(), 0.5, 0.5, 2)?, expected);
        }
        let mut masked = RootReadout::new(2, Q, Rule::GREEDY);
        masked.eligible = Some(&[false, true, true, true]);
        let masked = masked.prepare()?;
        assert_eq!(
            masked.action_returns(saved.as_steps(), 0.5, 0.5, 1),
            Err(Error::Transition { row: 0 })
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn immutable_action_indices_survive_multiple_device_lookups() -> Result<(), Error> {
    use arbolearn_device::cuda::CudaRootBatch;

    let mut roots = CudaRootBatch::from_scores(2, Q, None, None, 0)?;
    let masked = CudaRootBatch::from_scores(2, Q, None, Some(&[true, true, true, false]), 0)?
        .prepare(Rule::GREEDY)?;
    let wrong = CudaRootBatch::from_scores(4, Q, None, None, 0)?.prepare(Rule::GREEDY)?;
    for mu in [None, Some([0.75, f64::NAN, f64::NAN, 0.5].as_slice())] {
        let steps = inputs(mu);
        let saved = roots.record_actions(steps)?;
        assert_eq!(saved.shape(), (3, 2));
        assert_eq!(saved.decision_shape(), (2, 2));
        assert_eq!(saved.payload_bytes(), 6 * 5 * 8);
        let bad = roots.record_actions(TraceSteps {
            next_actions: &[2, i32::MIN, -1, 1],
            ..steps
        })?;
        assert_eq!(
            bad.traces(&masked).err(),
            Some(Error::Transition { row: 0 })
        );
        assert_eq!(
            saved.read_returns(&masked, 1., 1.).err(),
            Some(Error::Transition { row: 3 })
        );
        assert_eq!(saved.traces(&wrong).err(), Some(Error::Dimensions));
        assert_eq!(
            saved.read_returns(&masked, f64::NAN, 1.).err(),
            Some(Error::Config)
        );
        for rule in RULES {
            let expected = RootReadout::new(2, Q, rule).action_returns(steps, 0.5, 0.5)?;
            let labels = roots.prepare(rule)?;
            let mut frozen = saved.traces(&labels)?;
            assert_eq!(saved.read_returns(&labels, 0.5, 0.5)?.as_slice(), expected);
            assert_eq!(
                saved.traces_from_scores(&mut roots, rule)?.run(0.5, 0.5)?,
                expected
            );
            assert_eq!(frozen.run(0.5, 0.5)?, expected);
        }
    }
    Ok(())
}
