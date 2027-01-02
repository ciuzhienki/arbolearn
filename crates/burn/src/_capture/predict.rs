//! Reuse CubeCL input storage for fixed-size Burn predictions.

use super::Recording;
use crate::{_cube::Import, Device, Error, Mlp, Network};
#[cfg(any(feature = "profile-graph", all(test, not(feature = "cpu"))))]
use crate::{MlpWeights, ResidualConfig, ResidualNet};
use burn::{
    backend::{Cuda, DType},
    tensor::{Tensor, TensorData, Transaction},
};
use burn_cubecl::tensor::CubeTensor;
use cubecl::{client::Client, cuda::CudaDevice, server::Handle};

/// Sealed constructors build a private snapshot. A user-defined Network
/// might capture tensors that are shared with another thread or stream.
pub struct Predictor<M = Mlp> {
    // The graph must be dropped before its inputs.
    graph: Option<Recording<Tensor<2>>>,
    model: M,
    inputs: Tensor<2>,
    storage: Handle,
    client: Client,
}

#[cfg(any(feature = "profile-graph", all(test, not(feature = "cpu"))))]
impl Predictor {
    pub fn new(weights: &MlpWeights, data: TensorData, capture: bool) -> Result<Self, Error> {
        let model = Mlp::from_weights(weights, &Device::cuda(0))?;
        Self::build(model, data, 0, capture)
    }
}

#[cfg(any(feature = "profile-graph", all(test, not(feature = "cpu"))))]
impl Predictor<ResidualNet> {
    pub fn residual(
        config: ResidualConfig,
        weights: &[f32],
        reduce: bool,
        data: TensorData,
    ) -> Result<Self, Error> {
        let model = ResidualNet::from_weights(config, weights, &Device::cuda(0))?;
        let model = if reduce {
            model.with_reduction_heads()
        } else {
            model
        };
        Self::build(model, data, 0, true)
    }
}

impl<M: Network> Predictor<M> {
    pub(super) fn build(
        mut model: M,
        data: TensorData,
        ordinal: usize,
        capture: bool,
    ) -> Result<Self, Error> {
        let (bytes, shape, dtype) = data.into_parts();
        let &[rows, width] = shape.as_slice() else {
            return Err(Error::Dimensions);
        };
        if dtype != DType::F32
            || rows == 0
            || width != model.inputs()
            || rows
                .checked_mul(width)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                != Some(bytes.len())
        {
            return Err(Error::Dimensions);
        }
        let device = Device::cuda(ordinal);
        let gpu = cubecl::Device::Cuda(CudaDevice { index: ordinal });
        let client = gpu.client();
        let storage = client.create(bytes);
        let raw = CubeTensor::new_contiguous(client.clone(), gpu, shape, storage.clone(), dtype);
        let inputs = Tensor::<2>::from_primitive::<Cuda>(Cuda::import(raw));
        let graph = if capture {
            client
                .check([&storage])
                .map_err(|_| Error::Cuda("initializing Burn graph inputs"))?;
            let snapshot = &mut model;
            let batch = inputs.clone();
            Some(Recording::new(&device, move || {
                crate::_network::forward(snapshot, batch.clone())
            })?)
        } else {
            None
        };
        Ok(Self {
            graph,
            model,
            inputs,
            storage,
            client,
        })
    }

    pub fn predict(&mut self, refresh: Option<TensorData>) -> Result<Vec<f32>, Error> {
        self.run(refresh, None)
    }

    // Only a private graph with independent rows can leave part of the previous input in place.
    pub(super) fn predict_prefix(&mut self, data: TensorData) -> Result<Vec<f32>, Error>
    where
        M: super::Snapshot,
    {
        let &[rows, _] = data.shape().as_slice() else {
            return Err(Error::Dimensions);
        };
        if !M::INDEPENDENT_ROWS
            || self.graph.is_none()
            || !(1..self.inputs.dims()[0]).contains(&rows)
        {
            return Err(Error::Dimensions);
        }
        self.run(Some(data), Some(rows))
    }

    fn run(
        &mut self,
        refresh: Option<TensorData>,
        prefix: Option<usize>,
    ) -> Result<Vec<f32>, Error> {
        if let Some(graph) = &self.graph {
            graph.check_stream()?;
            return graph.stream.executes(|| self.forward(refresh, prefix));
        }
        self.forward(refresh, prefix)
    }

    fn forward(
        &mut self,
        refresh: Option<TensorData>,
        prefix: Option<usize>,
    ) -> Result<Vec<f32>, Error> {
        if let Some(data) = refresh {
            let [capacity, width] = self.inputs.dims();
            let rows = prefix.unwrap_or(capacity);
            if data.dtype() != DType::F32 || data.shape().as_slice() != [rows, width] {
                return Err(Error::Dimensions);
            }
            // Construction checked and initialized the full extent. The client writes exactly the supplied bytes to the same handle.
            let bytes = data.into_bytes();
            if self.storage.size_in_used() != (capacity * width * size_of::<f32>()) as u64
                || bytes.len() != rows * width * size_of::<f32>()
            {
                return Err(Error::Dimensions);
            }
            self.client.write(&self.storage, bytes);
        }
        let download = |output: Tensor<2>| {
            let data = if let Some(rows) = prefix {
                let [data]: [TensorData; 1] = Transaction::default()
                    .register(output.narrow(0, 0, rows))
                    .try_execute()
                    .map_err(|_| Error::Output)?
                    .try_into()
                    .map_err(|_| Error::Output)?;
                data
            } else {
                output.try_into_data().map_err(|_| Error::Output)?
            };
            data.try_into_vec::<f32>().map_err(|_| Error::Output)
        };
        if let Some(graph) = &mut self.graph {
            // SAFETY: The model and inputs stay private to the recording thread until graph drop. Both reads materialize a nonempty result on the same stream and wait for the whole replay.
            unsafe {
                graph.read_with(
                    |launch| {
                        crate::_cube::after_writes(&self.client, [&self.storage], || {
                            launch.submit()
                        })
                    },
                    |output| download(output.clone()),
                )
            }
        } else {
            download(self.model.forward(self.inputs.clone()))
        }
    }
}

#[cfg(all(test, not(feature = "cpu")))]
mod tests {
    use super::*;

    #[test]
    fn prefix_refresh_preserves_the_suffix_and_public_shape() -> Result<(), Error> {
        use cubecl_environment::stream::StreamId;
        let d = Device::cuda(0);
        if !crate::_cube::eager_cuda(&d) {
            return Ok(());
        }
        let weights = Mlp::new(3, 5, 7, &d, 91)?.export()?;
        let data = |n: usize, value: f32| TensorData::new(vec![value; n * 3], [n, 3]);
        let mut runner = Predictor::new(&weights, data(5, 1.), true)?;
        let mut previous = runner.predict(None)?;
        for invalid in [0, 5, 6] {
            assert_eq!(
                runner.predict_prefix(data(invalid, 2.)),
                Err(Error::Dimensions)
            );
        }
        for invalid in [
            TensorData::new(vec![2f32; 4], [1, 4]),
            TensorData::new(vec![2i32; 3], [1, 3]),
        ] {
            assert_eq!(runner.predict_prefix(invalid), Err(Error::Dimensions));
        }
        assert_eq!(runner.predict(Some(data(1, 2.))), Err(Error::Dimensions));
        let other = StreamId::allocate();
        if other != StreamId::current() {
            assert!(matches!(
                other.executes(|| runner.predict_prefix(data(1, 3.))),
                Err(Error::Cuda(_))
            ));
        }
        assert_eq!(runner.predict(None)?, previous);
        let mut inputs = [1.; 15];
        for rows in [1, 3, 2, 4] {
            let value = 1. + rows as f32;
            let head = runner.predict_prefix(data(rows, value))?;
            let full = runner.predict(None)?;
            assert_eq!(head, &full[..rows * 7]);
            assert_eq!(&full[rows * 7..], &previous[rows * 7..]);
            inputs[..rows * 3].fill(value);
            assert_eq!(
                runner
                    .inputs
                    .clone()
                    .try_into_vec_as::<f32>()
                    .map_err(|_| Error::Output)?,
                inputs
            );
            previous = full;
        }
        Ok(())
    }

    #[test]
    fn only_independent_rows_can_ignore_a_stale_nan() -> Result<(), Error> {
        use crate::{_capture::Snapshot, _inference::Inference};
        use burn::module::Module;

        #[derive(Module, Debug)]
        struct Coupled {
            dense: Mlp,
        }

        impl Network for Coupled {
            fn inputs(&self) -> usize {
                1
            }
            fn outputs(&self) -> usize {
                1
            }
            fn forward(&self, input: Tensor<2>) -> Tensor<2> {
                let x = self.dense.forward(input);
                x.clone() + x.sum_dim(0)
            }
        }

        impl Snapshot for Coupled {
            fn snapshot(&self, device: &Device) -> Result<Self, Error> {
                Ok(Self {
                    dense: self.dense.snapshot(device)?,
                })
            }
        }

        let d = Device::cuda(0);
        if !crate::_cube::eager_cuda(&d) {
            return Ok(());
        }
        // The head computes 0 * relu(2x) + relu(x). The largest finite input gives 0 * infinity and a NaN.
        let model = Mlp::from_weights(
            &MlpWeights {
                inputs: 1,
                hidden: 2,
                outputs: 1,
                data: vec![2., 1., 0., 0., 0., 1., 0.],
            },
            &d,
        )?
        .with_reductions();
        let direct = Inference::new(&model, &d).capture(0, 3)?;
        assert_eq!(direct.scores(vec![1., 2., f32::MAX]), Err(Error::Output));
        assert_eq!(direct.scores(vec![3.])?, [3.]);
        assert_eq!(direct.scores(vec![4., 5.])?, [4., 5.]);
        {
            let runner = direct.model.runner.borrow();
            let output = runner
                .graph
                .as_ref()
                .unwrap()
                .output
                .clone()
                .try_into_vec_as::<f32>()
                .map_err(|_| Error::Output)?;
            assert!(output[2].is_nan());
        }
        assert_eq!(
            direct.scores(vec![1., 2., 3., 4., f32::MAX]),
            Err(Error::Output)
        );
        assert_eq!(direct.scores(vec![9.])?, [9.]);
        assert_eq!(
            direct.scores(vec![6., 7., 8., 2., 4.])?,
            [6., 7., 8., 2., 4.]
        );
        let coupled = Inference::new(&Coupled { dense: model }, &d).capture(0, 3)?;
        assert_eq!(
            coupled.model.score(vec![2., 4.], &d),
            Err(Error::Dimensions)
        );
        // A tail [2, 4] repeats its first row after [6, 7, 8].
        assert_eq!(
            coupled.scores(vec![6., 7., 8., 2., 4.])?,
            [27., 28., 29., 10., 12.]
        );
        Ok(())
    }

    #[test]
    fn a_stream_override_cannot_replace_the_captured_input() -> Result<(), Error> {
        use cubecl_environment::stream::StreamId;
        let d = Device::cuda(0);
        if !crate::_cube::eager_cuda(&d) {
            return Ok(());
        }
        let weights = Mlp::new(2, 5, 3, &d, 91)?.export()?;
        let data = |x: f32| TensorData::new(vec![x, -x], [1, 2]);
        let mut graph = Predictor::new(&weights, data(1.), true)?;
        let original = graph.predict(None)?;
        let other = StreamId::allocate();
        if other != StreamId::current() {
            other.executes(|| {
                for changed in [None, Some(data(-2.))] {
                    assert!(matches!(graph.predict(changed), Err(Error::Cuda(_))));
                }
            });
            assert_eq!(graph.predict(None)?, original);
        }
        Ok(())
    }

    #[cfg(all(feature = "cube-loss", feature = "cube-adam"))]
    #[test]
    fn failed_writes_cannot_replay_an_earlier_prediction() -> Result<(), Error> {
        use crate::_cube::{eager_cuda, raw, refresh::tests::mark_stale};
        let d = Device::cuda(0);
        if !eager_cuda(&d) {
            return Ok(());
        }
        let weights = Mlp::new(2, 5, 3, &d, 91)?.export()?;
        let data = |x: f32| TensorData::new(vec![x, -x], [1, 2]);
        let mut graph = Predictor::new(&weights, data(1.), true)?;
        let original = graph.predict(None)?;
        mark_stale(&raw(&graph.inputs).ok_or(Error::Dimensions)?);
        assert!(matches!(graph.predict(None), Err(Error::Cuda(_))));
        let expected = Predictor::new(&weights, data(-2.), true)?.predict(None)?;
        assert_ne!(original, expected);
        assert_eq!(graph.predict(Some(data(-2.)))?, expected);
        assert_eq!(graph.predict(None)?, expected);
        Ok(())
    }

    #[test]
    fn residual_graph_keeps_a_private_snapshot_and_refreshes_both_heads() {
        let config = ResidualConfig {
            image: [3, 5, 2],
            width: 7,
            blocks: 1,
            actions: 16,
            values: 2,
        };
        let d = Device::cuda(0);
        if !crate::_cube::eager_cuda(&d) {
            return;
        }
        let model = ResidualNet::new(config, &d, 123).unwrap();
        let input = |offset| {
            TensorData::new(
                (0..90)
                    .map(|i| ((offset + i) % 7) as f32 / 7.)
                    .collect::<Vec<_>>(),
                [3, 30],
            )
        };
        let mut graph =
            Predictor::residual(config, &model.export().unwrap(), false, input(1)).unwrap();
        let original = graph.predict(None).unwrap();
        for offset in [2, 3, 1] {
            let data = input(offset);
            let expected = model
                .forward(Tensor::from_data(data.clone(), &d))
                .into_data();
            let rows = if offset == 3 { 2 } else { 1 };
            let short = TensorData::new(
                data.as_slice::<f32>().unwrap()[..rows * 30].to_vec(),
                [rows, 30],
            );
            let head = graph.predict_prefix(short).unwrap();
            let now = graph.predict(Some(data)).unwrap();
            assert_eq!(head, &now[..rows * 18]);
            assert_eq!(now.len(), 3 * 18);
            for (a, b) in now.iter().zip(expected.as_slice::<f32>().unwrap()) {
                assert!((a - b).abs() < 5e-6 + 5e-5 * b.abs());
            }
            assert_eq!(now == original, offset == 1);
        }
    }

    #[test]
    fn refreshed_input_reaches_the_same_network_and_unchanged_replay_retains_it() {
        let device = Device::cuda(0);
        for (n, width, hidden, outputs) in [(1, 5, 7, 3), (13, 17, 31, 4), (64, 32, 64, 11)] {
            let model = Mlp::new(width, hidden, outputs, &device, 7123).unwrap();
            let weights = model.export().unwrap();
            let make = |offset| {
                TensorData::new(
                    (0..n * width)
                        .map(|i| ((i + offset) % 19) as f32 * 0.125 - 1.)
                        .collect::<Vec<_>>(),
                    [n, width],
                )
            };
            for capture in [false, true] {
                if capture && !crate::_cube::eager_cuda(&device) {
                    assert!(matches!(
                        Predictor::new(&weights, make(0), true),
                        Err(Error::Cuda(_))
                    ));
                    continue;
                }
                let mut run = Predictor::new(&weights, make(0), capture).unwrap();
                assert_eq!(
                    run.storage.size_in_used(),
                    (n * width * size_of::<f32>()) as u64
                );
                for i in [1, 15, 1, 5] {
                    let data = make(i);
                    let expected = model
                        .forward(Tensor::from_data(data.clone(), &device))
                        .into_data();
                    let actual = run.predict(Some(data)).unwrap();
                    assert_eq!(actual.len(), n * outputs);
                    for (x, y) in actual.iter().zip(expected.as_slice::<f32>().unwrap()) {
                        assert!((x - y).abs() < 5e-6 + 5e-5 * y.abs(), "{x} != {y}");
                    }
                    assert!(
                        run.predict(Some(TensorData::new(vec![0f32; n * width], [width, n])))
                            .is_err()
                    );
                    assert!(
                        run.predict(Some(TensorData::new(vec![1i32; n * width], [n, width])))
                            .is_err()
                    );
                    assert_eq!(run.predict(None).unwrap(), actual);
                }
            }
        }
    }
}
