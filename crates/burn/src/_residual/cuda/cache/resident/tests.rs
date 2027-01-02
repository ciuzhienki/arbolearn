use super::*;
use crate::ResidualConfig;
use cubecl::prelude::*;

#[cube(launch)]
#[allow(clippy::indexing_slicing)]
fn refresh(sequence: u32, target: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < target.len() {
        target[i] = ((i as u32 + sequence) % 17u32) as f32 * 0.0625f32;
    }
}

// Give the graph a different observation grid for every call. Going
// through CubeCL here also exercises the writer-to-reader fence.
pub(super) fn write(grid: &CudaMatrix<f32>, sequence: u32) {
    let (n, width) = grid.shape();
    let client = grid.client();
    // SAFETY: A barrier or stream order protects each write. This is the
    // only outstanding writer and it uses the matrix's own client.
    unsafe {
        refresh::launch(
            client,
            CubeCount::Static((n * width).div_ceil(128) as u32, 1, 1),
            CubeDim::new(client, 128),
            sequence,
            grid.arg(),
        );
    }
}

#[test]
fn wrong_width_and_empty_grids_are_rejected() -> Result<(), Error> {
    let model = super::super::tiny_model()?;
    for n in [0, usize::MAX] {
        assert_eq!(model.resident_workspace_bytes(n), Err(Error::Dimensions));
    }
    assert!(CudaMatrix::<f32>::from_rows(0, vec![0.], 0).is_err());
    assert!(CudaMatrix::<f32>::from_rows(1, vec![], 0).is_err());
    assert!(CudaMatrix::<f32>::from_rows(2, vec![0.; 5], 0).is_err());
    let input = CudaMatrix::from_rows(2, vec![0.; 6], 0).unwrap();
    assert!(matches!(
        model.prepare_resident(input),
        Err(Error::Dimensions)
    ));
    Ok(())
}

#[test]
fn invalid_rows_are_visible_even_if_the_logits_are_masked() -> Result<(), Error> {
    let model = super::super::tiny_model()?;
    let input =
        CudaMatrix::from_rows(1, vec![1., f32::NAN, f32::MAX, 0., f32::NEG_INFINITY], 0).unwrap();
    let mut batch = model.prepare_resident(input)?;
    assert!(batch.ready()?.buffers.inner.is_none());
    for i in 0..3 {
        if i > 0 {
            batch.capture()?;
        }
        let result = batch.run()?.read().unwrap();
        let rows = result.as_chunks::<2>().0;
        assert_eq!(rows[0][0], 2.);
        assert!((rows[0][1] - (-1f32).tanh()).abs() < 1e-6);
        assert_eq!(rows[3], [0.; 2]);
        for row in [1, 2, 4] {
            assert!(rows[row].iter().all(|x| x.is_nan()));
        }
    }
    Ok(())
}

#[test]
fn every_network_layout_preserves_the_observation_and_head_order() -> Result<(), Error> {
    let config = ResidualConfig {
        image: [5, 7, 2],
        width: 16,
        blocks: 1,
        actions: 5,
        values: 2,
    };
    let weights: Vec<_> = (0..config.parameters()?)
        .map(|i| ((i * 17 % 113) as f32 - 56.) / 800.)
        .collect();
    let inputs = config.image.iter().product();
    for mode in [Mode::Inference, Mode::Training, Mode::Winograd] {
        let model = match mode {
            Mode::Winograd => CudaResidual::from_weights_winograd(config, &weights, 0)?,
            Mode::Inference => CudaResidual::from_weights(config, &weights, 0)?,
            Mode::Training => CudaResidual::load(config, &weights, 0, mode)?,
        };
        for n in [9, 1, 5] {
            let x: Vec<_> = (0..n * inputs)
                .map(|i| ((i * 11 + i / 7) % 103) as f32 / 60. - 0.8)
                .collect();
            let expected = model.predict(&x)?;
            let input = CudaMatrix::from_rows(inputs, x.clone(), 0).unwrap();
            let bytes = model.resident_workspace_bytes(n)?;
            let mut batch = model.prepare_resident(input)?;
            let b = &batch.ready()?.buffers;
            let actual = batch.ready()?.workspace.len()
                + size_of::<f32>()
                    * (b.current.len()
                        + b.inner.as_ref().unwrap().len()
                        + b.bias.as_ref().map_or(0, |bias| bias.zeros.len())
                        + b.features.len()
                        + b.output.len()
                        + n * (inputs + config.actions + config.values));
            assert_eq!(bytes, actual);
            assert_eq!(batch.workspace_bytes(), actual);
            for i in 0..3 {
                if i > 0 {
                    batch.capture()?;
                }
                let result = batch.run()?;
                assert_eq!(result.shape(), (n, config.actions + config.values));
                for (a, b) in result.read().unwrap().iter().zip(&expected) {
                    assert!((a - b).abs() < 1e-5, "{a} vs {b}");
                }
                assert_eq!(batch.observations()?.read().unwrap(), x);
            }
        }
    }
    Ok(())
}

#[test]
fn graphs_read_fresh_features_across_streams_and_recover_after_a_failed_recording()
-> Result<(), Error> {
    use super::super::super::graph;
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
    for blocks in 0..=2 {
        let config = ResidualConfig {
            image: [3, 5, 2],
            width: 8,
            blocks,
            actions: 4,
            values: 1,
        };
        let weights = (0..config.parameters()?)
            .map(|i| (i % 23) as f32 / 512.)
            .collect::<Vec<_>>();
        let model = CudaResidual::from_weights(config, &weights, 0)?;
        let grid = std::thread::spawn(|| {
            let matrix = CudaMatrix::from_rows(30, vec![0.; 30 * 9], 0).unwrap();
            write(&matrix, 1);
            matrix
        })
        .join()
        .unwrap();
        let mut batch = model.prepare_resident(grid)?;
        batch.run()?;
        let stream = model.stream.clone();
        assert!(matches!(
            graph::capture(&stream, || Err(Error::Dimensions)),
            Err(Error::Dimensions)
        ));
        let unwind = catch_unwind(AssertUnwindSafe(|| {
            graph::capture(&stream, || resume_unwind(Box::new(())))
        }));
        assert!(unwind.is_err());
        batch.capture()?;
        for turn in 1..=5 {
            if turn > 1 {
                write(batch.observations()?, turn);
            }
            let got = batch.run()?.read().unwrap();
            let x = (0..30 * 9)
                .map(|i| ((i + turn) % 17) as f32 / 16.)
                .collect::<Vec<_>>();
            let wanted = model.predict(&x)?;
            assert_eq!(got.len(), wanted.len());
            for (a, b) in got.into_iter().zip(wanted) {
                assert!((a - b).abs() < 1e-5, "turn {turn}: {a} vs {b}");
            }
        }
    }
    Ok(())
}

mod timings;

#[test]
fn queued_graph_refreshes_each_call_and_drains_on_early_exit() -> Result<(), Error> {
    use cubecl_environment::stream::StreamId;
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
    let model = super::super::tiny_model()?;
    let mut batch = model.prepare_resident(CudaMatrix::from_rows(1, vec![0.; 129], 0).unwrap())?;
    let other = StreamId::allocate();
    if other != StreamId::current() {
        assert!(other.executes(|| batch.with_queue(|_| ())).is_err());
        assert!(batch.ready()?.graph.is_none());
    }
    let aborted = catch_unwind(AssertUnwindSafe(|| {
        batch.with_queue(|q| {
            write(q.observations(), 4);
            q.run().unwrap();
            resume_unwind(Box::new(()))
        })
    }));
    assert!(aborted.is_err());
    let early = batch.with_queue(|q| {
        write(q.observations(), 5);
        q.run()?;
        Err::<(), _>(Error::Dimensions)
    })?;
    assert_eq!(early, Err(Error::Dimensions));
    // The CPU and CUDA libraries can round tanh differently. Build a
    // direct resident reference for a bitwise comparison on the GPU.
    let reference = |turn: u32| -> Result<Vec<f32>, Error> {
        let x = (0..129)
            .map(|i| ((i + turn) % 17) as f32 / 16.)
            .collect::<Vec<_>>();
        let host = model.predict(&x)?;
        let mut direct = model.prepare_resident(CudaMatrix::from_rows(1, x, 0).unwrap())?;
        let gpu = direct.run()?.read().unwrap();
        assert_eq!(host.len(), gpu.len());
        for (a, b) in gpu.iter().zip(host) {
            assert!((a - b).abs() <= f32::EPSILON);
        }
        Ok(gpu)
    };
    let first = reference(6)?;
    let last = reference(12)?;
    let changed = StreamId::allocate();
    batch.with_queue(|q| -> Result<(), Error> {
        if changed != StreamId::current() {
            assert!(changed.executes(|| q.run().is_err()));
        }
        for turn in 6..=12 {
            write(q.observations(), turn);
            let result = q.run()?;
            if turn == 6 || turn == 12 {
                let expected = if turn == 6 { &first } else { &last };
                assert_eq!(&result.read().unwrap(), expected);
            }
        }
        Ok(())
    })??;
    assert_eq!(batch.run()?.read().unwrap(), last);
    Ok(())
}
