use super::*;
use crate::supervised::PreparedBatch;
use burn::backend::{Cuda, distributed};
use cubecl_environment::stream::StreamId;

fn primed(device: &Device) -> Result<(Supervised<Mlp>, [PreparedBatch; 2]), Error> {
    let mut peer = learner(device, CrossEntropy)?;
    let data = [
        peer.prepare(&[&SOFT, &HARD])?,
        peer.prepare(&[&HARD, &HARD])?,
    ];
    peer.update(&[&SOFT])?;
    Ok((peer, data))
}

#[test]
fn a_stream_override_cannot_advance_either_copy_of_a_checkpoint() -> TestResult {
    let device = Device::cuda(0);
    let (mut peer, data) = primed(&device)?;
    let start = peer.checkpoint()?;
    let before = peer.model().export()?;
    // Both restores retain the same parameter IDs. Only one session changes streams.
    let make = || learner(&device, CrossEntropy);
    let (mut left, mut right) = (make()?, make()?);
    left.restore(&start)?;
    right.restore(&start)?;
    let mut first = left.cuda_window(&data, 1)?;
    let mut second = right.cuda_window(&data, 1)?;
    let owner = StreamId::current();
    let mut other = StreamId::allocate();
    if other == owner {
        other = StreamId::allocate();
    }
    assert_ne!(other, owner);
    let denied = other.executes(|| first.update(&[1, 0], &[RATE; 2]));
    assert!(matches!(denied, Err(Error::Cuda(_))));
    assert_eq!(StreamId::current(), owner);
    assert_eq!((first.step(), second.step()), (1, 1));
    for live in [first.learner(), second.learner()] {
        assert_eq!(live.model().export()?, before);
    }
    same_values(
        &second.update(&[0, 1], &[RATE; 2])?,
        &peer.fit_prepared(&data)?,
    );
    same_model(second.learner(), &peer)?;
    assert_eq!((first.step(), second.step()), (1, 3));
    assert_eq!(first.learner().model().export()?, before);
    let published = second.learner().model().export()?;
    drop(second);

    peer.restore(&start)?;
    let losses = first.update(&[1, 0], &[RATE; 2])?;
    same_values(&losses, &peer.fit_prepared(data.iter().rev())?);
    same_model(first.learner(), &peer)?;
    assert_eq!(first.step(), 3);
    assert_ne!(first.learner().model().export()?, published);
    assert_eq!(right.model().export()?, published);
    Ok(())
}

#[test]
fn starting_sync_after_capture_blocks_updates_until_close() -> TestResult {
    // Isolate the global Burn service. Require a marker in case the test filter matches nothing.
    const CHILD: &str = "ARBOLEARN_WINDOW_SYNC_CHILD";
    const DONE: &str = "local window resumed";
    let (_, path) = module_path!().split_once("::").ok_or("missing module")?;
    let name = format!("{path}::starting_sync_after_capture_blocks_updates_until_close");
    let args = ["--exact", name.as_str(), "--test-threads=1", "--nocapture"];
    if std::env::var(CHILD).as_deref() != Ok("1") {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(args)
            .env(CHILD, "1")
            .output()?;
        let log = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && log.contains(DONE),
            "{log}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(());
    }
    assert!(
        std::env::args_os()
            .skip(1)
            .eq(args.map(std::ffi::OsString::from))
    );

    let device = Device::cuda(0);
    let (mut peer, data) = primed(&device)?;
    let mut live = learner(&device, CrossEntropy)?;
    live.restore(&peer.checkpoint()?)?;
    let mut session = live.cuda_window(&data, 1)?;
    let before = session.learner().model().export()?;
    let client = distributed::get_distributed_sync_client::<Cuda>;
    assert!(client().is_none());
    distributed::start_distributed_sync_server::<Cuda>(
        &[cubecl::Device::Cuda(cubecl::cuda::CudaDevice { index: 0 })],
        distributed::DistributedConfig {
            all_reduce_op: distributed::ReduceOperation::Mean,
        },
    );
    let active = client().is_some();
    let denied = session.update(&[0, 1], &[RATE; 2]);
    distributed::close_distributed_sync_server::<Cuda>();
    assert!(active && client().is_none());
    assert!(matches!(denied, Err(Error::Cuda(_))));
    assert_eq!(session.step(), 1);
    assert_eq!(session.learner().model().export()?, before);
    same_values(
        &session.update(&[0, 1], &[RATE; 2])?,
        &peer.fit_prepared(&data)?,
    );
    assert_eq!(session.step(), 3);
    same_model(session.learner(), &peer)?;
    println!("{DONE}");
    Ok(())
}

use burn_pack::{DType, Reader};

fn history(a: &Supervised<Mlp>, b: &Supervised<Mlp>) -> TestResult {
    same_model(a, b)?;
    let [a, b] = [
        Reader::from_bytes(a.optimizer.into_bytes()?)?,
        Reader::from_bytes(b.optimizer.into_bytes()?)?,
    ];
    assert_eq!(a.scalars(), b.scalars());
    assert_eq!(a.metadata(), b.metadata());
    let [a, b] = [a.into_tensors()?, b.into_tensors()?].map(|mut items| {
        items.sort_by(|x, y| x.name.cmp(&y.name));
        items
    });
    // First and second moments for each matrix and each bias.
    assert_eq!((a.len(), b.len()), (8, 8));
    for (a, b) in a.into_iter().zip(b) {
        let (n, t, s, id, x) = a.into_parts()?;
        let (m, u, d, other, y) = b.into_parts()?;
        assert!(matches!(t, DType::F32 | DType::Flex32));
        assert_eq!((n, t, s, id), (m, u, d, other));
        let values = |bytes: &[u8]| {
            let (words, rest) = bytes.as_chunks::<4>();
            assert!(rest.is_empty());
            words
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect::<Vec<_>>()
        };
        same_values(&values(&x), &values(&y));
    }
    Ok(())
}

#[test]
fn every_failure_keeps_the_last_complete_window() -> TestResult {
    let device = Device::cuda(0);
    let mut reference = learner(&device, MeanSquaredError)?;
    let mut live = learner(&device, MeanSquaredError)?;
    let data = [&HARD, &SOFT, &SOFT, &THIRD]
        .map(|row| reference.prepare(&[row, &HARD]))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let first = data.first().ok_or(Error::EmptyBatch)?;
    assert!(live.cuda_window(&data, 2).is_err());
    reference.update_prepared(first)?;
    live.restore(&reference.checkpoint()?)?;
    for width in [0, 3, 5] {
        assert!(live.cuda_window(&data, width).is_err());
    }
    let frozen = live.predictor();
    let before = frozen.predict(&[SOFT.0, HARD.0])?;
    let mut session = live.cuda_window(&data, 2)?;
    for pass in 0..2 {
        assert_eq!(session.update(&[], &[]), Err(Error::Dimensions));
        assert_eq!(session.update(&[0], &[RATE]), Err(Error::Dimensions));
        assert!(session.update(&[0], &[RATE, f64::NAN]).is_err());
        assert_eq!(session.update(&[0, 2], &[RATE; 4]), Err(Error::Dimensions));
        assert_eq!(
            session.update(&[0, 0, 0], &[RATE; 6]),
            Err(Error::Dimensions)
        );
        assert_eq!(session.update(&[1], &[RATE; 2]), Err(Error::NonFiniteLoss));
        // Fail early and late. Even a valid last group cannot hide a bad first one.
        for order in [[0, 1], [1, 0]] {
            assert_eq!(
                session.update(&order, &[RATE; 4]),
                Err(Error::NonFiniteLoss)
            );
            history(session.learner(), &reference)?;
        }
        // Complete all replays, then fail while binding each optimizer slot.
        for parameter in 1..=4 {
            assert_eq!(
                session.fail_during_install(&[0, 0], &[RATE; 4], parameter),
                Err(Error::Output)
            );
            history(session.learner(), &reference)?;
        }
        assert_eq!(session.step(), 1 + 2 * pass);
        let losses = session.update(&[0], &[RATE; 2])?;
        same_values(&losses, &reference.fit_prepared(data.iter().take(2))?);
        history(session.learner(), &reference)?;
    }
    let bytes = session.learner().checkpoint()?.to_bytes()?;
    drop(session);
    assert_eq!(before, frozen.predict(&[SOFT.0, HARD.0])?);
    let mut restored = learner(&device, MeanSquaredError)?;
    restored.restore(&Checkpoint::from_bytes(bytes)?)?;
    let expected = reference.update_prepared(first)?;
    for candidate in [&mut live, &mut restored] {
        close(candidate.update_prepared(first)?.into(), expected.into());
        history(candidate, &reference)?;
    }
    Ok(())
}

#[test]
fn windows_resume_after_two_root_cleanup_intervals() -> TestResult {
    let device = Device::cuda(0);
    let mut reference = learner(&device, CrossEntropy)?;
    let data = [
        reference.prepare(&[&SOFT, &HARD])?,
        reference.prepare(&[&HARD, &HARD])?,
    ];
    let first = data.first().ok_or(Error::EmptyBatch)?;
    reference.update_prepared(first)?;
    let mut live = learner(&device, CrossEntropy)?;
    live.restore(&reference.checkpoint()?)?;

    // Eager backward would collect roots during the experiment. Finish all
    // reference updates before recording. Keep only six weight snapshots.
    let mut oracle = Vec::with_capacity(129);
    for n in 1..=129 {
        let losses = reference.fit_prepared(&data)?;
        let weights = matches!(n, 63..=65 | 127..=129)
            .then(|| reference.model().export())
            .transpose()?;
        oracle.push((losses, weights));
    }

    // Four parameter tensors per publication reach the 256-root interval
    // at windows 64 and 128, independent of the number of steps per window.
    let mut session = live.cuda_window(&data, 1)?;
    for (i, (expected, weights)) in oracle.into_iter().enumerate() {
        let observed = session.update(&[0, 1], &[RATE; 2])?;
        same_values(&observed, &expected);
        assert_eq!(session.step(), 1 + 2 * (i + 1));
        if let Some(snapshot) = weights {
            same_values(&session.learner().model().export()?.data, &snapshot.data);
        }
    }
    drop(session);
    history(&live, &reference)?;
    close(
        live.update_prepared(first)?.into(),
        reference.update_prepared(first)?.into(),
    );
    history(&live, &reference)
}

#[test]
fn finite_loss_with_an_overflowing_adam_square_is_rejected_on_replay() -> TestResult {
    let device = Device::cuda(0);
    // Hidden activation and prediction both equal one, even with a large
    // feature. The slope of the squared loss is one on the failing row.
    let model = Mlp::from_weights(
        &MlpWeights {
            inputs: 1,
            hidden: 1,
            outputs: 1,
            data: vec![0., 1., 1., 0.],
        },
        &device,
    )?
    .with_reductions();
    let mut fit = Supervised::new(model, &device, MeanSquaredError, RATE)?;
    let good = fit.prepare(&[&([0.0f32], [1.0f32])])?;
    let bad = fit.prepare(&[&([2.0f32.powi(64)], [0.5f32])])?;
    assert_eq!(fit.update_prepared(&good)?, 0.);
    let before = fit.model().export()?;
    let mut window = fit.cuda_window(&[good, bad], 1)?;
    for order in [[0, 1], [1, 0]] {
        assert_eq!(window.update(&order, &[RATE; 2]), Err(Error::NonFiniteLoss));
        assert_eq!(window.step(), 1);
        assert_eq!(window.learner().model().export()?, before);
    }
    assert_eq!(window.update(&[0, 0], &[RATE; 2])?, [0., 0.]);
    assert_eq!(window.step(), 3);
    assert_eq!(window.learner().model().export()?, before);
    Ok(())
}
