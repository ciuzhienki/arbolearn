//! A delayed rejection on an Adam input must roll back the entire learner.
use super::CubeTensor;
use crate::{CudaUpdate, Device, Dqn, DqnConfig, Error, Mlp, MlpWeights, PrepareCudaUpdate};
use arbolearn::rl::{Discrete, Step, Transition};
use std::cell::Cell;

std::thread_local! {
    pub(super) static ARMED: Cell<bool> = const { Cell::new(false) };
    pub(super) static OUTPUT: Cell<Option<CubeTensor>> = const { Cell::new(None) };
}

#[derive(Clone, Copy, Debug)]
enum Path {
    Update,
    Fit,
    Replay,
}

fn probe(path: Path, rate: f64) -> Result<(), Error> {
    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let cfg = DqnConfig {
        learning_rate: rate,
        sync_every: 2,
        ..Default::default()
    };
    let initial = MlpWeights {
        inputs: 1,
        hidden: 1,
        outputs: 2,
        data: vec![0.; 6],
    };
    let mut learner = Dqn::new(Mlp::from_weights(&initial, &d)?, &d, cfg)?;
    let sample = |action| Transition {
        observation: Discrete::new([0f32], [0, 1]),
        action,
        info: (),
        next: Step::terminal(Discrete::new([0.], []), 0.),
    };
    let a = learner.prepare_returns(&[&sample(0)], &[1.])?;
    let b = learner.prepare_returns(&[&sample(1)], &[1.])?;
    let mut graph = match path {
        Path::Replay => Some(learner.prepare_cuda_update(&b)?),
        _ => None,
    };
    // With zero input and weights the unused second action still predicts
    // zero after fitting action zero. Both pre-step losses are exactly 0.5.
    if !matches!(path, Path::Fit) {
        assert_eq!(learner.update_prepared(&a)?.loss, 0.5);
    }
    let before = learner.model().export()?;
    let clock = learner.updates();
    let mut run = |agent: &mut Dqn<Mlp>| match path {
        Path::Update => agent.update_prepared(&b),
        Path::Fit => agent.fit_prepared([&a, &b])?.pop().ok_or(Error::Output),
        Path::Replay => graph.as_mut().ok_or(Error::Output)?.update(agent, &b, rate),
    };
    let mut reference = learner.clone();
    ARMED.set(true);
    let report = run(&mut learner);
    let out = OUTPUT.take().ok_or(Error::Output)?;
    let rejected = out.client.check([&out.handle]).is_err();
    let online = learner.model().export();
    let target = learner.target().export();
    assert!(rejected, "stale input did not reach the Adam output");
    assert!(
        matches!(report, Err(Error::Cuda(_) | Error::Output)),
        "a failed device write must not be committed"
    );
    assert_eq!(learner.updates(), clock);
    assert_eq!(online?, before);
    assert_eq!(target?, initial);
    // A one-off launch error must leave a retryable optimizer and graph.
    let retried = run(&mut learner)?;
    assert_eq!((retried.step, retried.loss, retried.synced), (2, 0.5, true));
    let expected = run(&mut reference)?;
    assert_eq!(retried.loss, expected.loss);
    assert_eq!(learner.model().export()?, learner.target().export()?);
    assert_eq!(learner.model().export()?, reference.model().export()?);
    // A second update also consumes the retried moments.
    learner.update_prepared(&a)?;
    reference.update_prepared(&a)?;
    assert_eq!(learner.model().export()?, reference.model().export()?);
    Ok(())
}

#[test]
fn update() -> Result<(), Error> {
    probe(Path::Update, 0.001)
}

#[test]
fn final_step_of_fit() -> Result<(), Error> {
    probe(Path::Fit, 0.001)
}

#[test]
fn high_rate() -> Result<(), Error> {
    probe(Path::Update, 1025.)
}

#[test]
fn high_rate_fit() -> Result<(), Error> {
    probe(Path::Fit, 1025.)
}

#[test]
fn recorded_gradient() -> Result<(), Error> {
    probe(Path::Replay, 0.001)
}

// Select the last trainable tensor of this MLP rather than whichever
// parameter happens to be visited first. Existing probes still arm any slot.
std::thread_local! {
    static OUTPUT_BIAS_AT: Cell<Option<usize>> = const { Cell::new(None) };
}

pub(super) fn select(time: usize, dims: &[usize]) -> bool {
    if !ARMED.get() {
        return false;
    }
    if let Some(prior) = OUTPUT_BIAS_AT.get() {
        if time != prior || dims != [2] {
            return false;
        }
        OUTPUT_BIAS_AT.set(None);
    }
    ARMED.replace(false)
}

fn transaction(recorded: bool, prior: usize) -> Result<(), Error> {
    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let cfg = DqnConfig {
        sync_every: 2,
        ..Default::default()
    };
    // Only the output bias has shape [2]. It has a nonzero gradient and
    // changes on both actions. Updates 2 and 4 copy it into the target.
    let initial = MlpWeights {
        inputs: 1,
        hidden: 1,
        outputs: 2,
        data: vec![0.; 6],
    };
    let mut agent = Dqn::new(Mlp::from_weights(&initial, &d)?, &d, cfg)?;
    let sample = |action| Transition {
        observation: Discrete::new([0f32], [0, 1]),
        action,
        info: (),
        next: Step::terminal(Discrete::new([0.], []), 0.),
    };
    let a = agent.prepare_returns(&[&sample(0)], &[0.75])?;
    let b = agent.prepare_returns(&[&sample(1)], &[-0.25])?;
    let mut graph = if recorded {
        Some(agent.prepare_cuda_update(&a)?)
    } else {
        None
    };
    agent.update_prepared(&a)?;
    let mut reference = agent.clone();
    let online = agent.model().export()?;
    let target = agent.target().export()?;
    assert_ne!(online, target);
    let mut run = |learner: &mut Dqn<Mlp>| match &mut graph {
        Some(recording) => recording.fit(
            learner,
            &[
                (&b, cfg.learning_rate),
                (&a, cfg.learning_rate),
                (&b, cfg.learning_rate),
            ],
        ),
        None => learner.fit_prepared([&b, &a, &b]),
    };
    OUTPUT_BIAS_AT.set(Some(prior));
    ARMED.set(true);
    let result = run(&mut agent);
    let out = OUTPUT.take().ok_or(Error::Output)?;
    let rejected = out.client.check([&out.handle]).is_err();
    eprintln!(
        "adam_fault recorded={recorded} prior={prior} result={result:?} rejected={rejected} updates={}",
        agent.updates()
    );
    assert!(rejected);
    assert!(matches!(result, Err(Error::Cuda(_) | Error::Output)));
    assert_eq!(agent.updates(), 1);
    assert_eq!(agent.model().export()?, online);
    assert_eq!(agent.target().export()?, target);

    // Reuse the same recording immediately: an early failure may also
    // have rejected writes to its private model and loss-copy slots.
    let retried = run(&mut agent)?;
    let expected = run(&mut reference)?;
    assert_eq!(retried, expected);
    assert_eq!(agent.updates(), 4);
    assert_eq!(agent.model().export()?, reference.model().export()?);
    assert_eq!(agent.target().export()?, reference.target().export()?);
    assert_eq!(agent.update_prepared(&a)?, reference.update_prepared(&a)?);
    assert_eq!(agent.model().export()?, reference.model().export()?);
    Ok(())
}

#[test]
fn ordinary_fit_rejects_middle_output_bias() -> Result<(), Error> {
    transaction(false, 2)
}

#[test]
fn ordinary_fit_rejects_final_output_bias() -> Result<(), Error> {
    transaction(false, 3)
}

#[test]
fn grouped_replay_rejects_first_output_bias() -> Result<(), Error> {
    transaction(true, 1)
}

#[test]
fn grouped_replay_rejects_middle_output_bias() -> Result<(), Error> {
    transaction(true, 2)
}

#[test]
fn grouped_replay_rejects_final_output_bias() -> Result<(), Error> {
    transaction(true, 3)
}
