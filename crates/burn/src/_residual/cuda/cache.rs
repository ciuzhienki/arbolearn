//! Keep exact cuDNN shapes separate from device capacity. The active batch can shrink or grow at every tree expansion.

use super::{CudaResidual, Data, Error, Layer};
use cudarc::{
    cublas::{Gemm, GemmConfig, sys::cublasOperation_t::CUBLAS_OP_N},
    cudnn::{ActivationForward, ConvForward, TensorDescriptor, sys::*},
    driver::CudaSlice,
};
use std::collections::VecDeque;

mod activation;
pub(super) use activation::{Bias, Forward, Source};
#[cfg(feature = "resident")]
mod resident;
#[cfg(feature = "resident")]
pub use resident::{CudaPredictor, CudaResidualBatch, CudaResidualQueue};

type Grid = TensorDescriptor<f32>;
type Algorithm = cudnnConvolutionFwdAlgo_t;
const SHAPES: usize = 128;

#[derive(Default)]
pub(super) struct Cache {
    plans: VecDeque<Plan>,
    storage: Option<Storage>,
}

impl Cache {
    pub(super) fn run(
        &mut self,
        model: &CudaResidual,
        n: usize,
        observations: &[f32],
    ) -> Result<Vec<f32>, Error> {
        // Look up recent sizes first. Evict in insertion order. Descriptors own no device grids.
        let plan = match self.plans.iter().rev().find(|p| p.n == n) {
            Some(plan) => plan,
            None => {
                let plan = Plan::new(model, n)?;
                if self.plans.len() == SHAPES {
                    self.plans.pop_front();
                }
                self.plans.push_back(plan);
                self.plans.back().ok_or(Error::Dimensions)?
            }
        };
        let storage = Storage::reserve(
            &mut self.storage,
            plan,
            || Buffers::new(model, plan),
            || {
                model
                    .stream
                    .alloc_zeros(plan.bytes)
                    .map_err(|_| Error::Cuda("workspace allocation"))
            },
        )?;
        storage
            .buffers
            .run(model, observations, plan, &mut storage.workspace)
    }
}

// Keep both allocations together. A failed growth must never pin a partially allocated batch.
struct Storage {
    buffers: Buffers,
    workspace: CudaSlice<u8>,
}

impl Storage {
    fn reserve<'a>(
        slot: &'a mut Option<Self>,
        plan: &Plan,
        grids: impl Fn() -> Result<Buffers, Error>,
        scratch: impl Fn() -> Result<CudaSlice<u8>, Error>,
    ) -> Result<&'a mut Self, Error> {
        let (n, bytes) = slot
            .as_ref()
            .map_or((0, 0), |s| (s.buffers.capacity, s.workspace.len()));
        // A smaller batch can need more convolution scratch space. Release any undersized components before allocating their replacements.
        if n < plan.n || bytes < plan.bytes {
            let (buffers, workspace) = slot.take().map_or((None, None), |s| {
                (
                    (n >= plan.n).then_some(s.buffers),
                    (bytes >= plan.bytes).then_some(s.workspace),
                )
            });
            let allocate = |buffers: Option<Buffers>,
                            workspace: Option<CudaSlice<u8>>|
             -> Result<Self, Error> {
                let workspace = workspace.map_or_else(&scratch, Ok)?;
                let buffers = buffers.map_or_else(&grids, Ok)?;
                Ok(Self { buffers, workspace })
            };
            *slot = Some(match allocate(buffers, workspace) {
                // The two historical peaks may not fit together. Retry once with only this plan's needs, after dropping the oversized component.
                Err(_) if n > plan.n || bytes > plan.bytes => allocate(None, None)?,
                other => other?,
            });
        }
        slot.as_mut().ok_or(Error::Dimensions)
    }
}

pub(super) struct Plan {
    pub(super) n: usize,
    pub(super) input: Grid,
    pub(super) hidden: Grid,
    pub(super) stem: Algorithm,
    pub(super) block: Algorithm,
    pub(super) bytes: usize,
    pub(super) in_len: usize,
    pub(super) len: usize,
    pub(super) out_len: usize,
    // Only residual blocks need a second hidden grid for the skip.
    inner_len: Option<usize>,
    // The convolution+ReLU entry point requires a zero bias per channel.
    bias_len: Option<usize>,
}

struct Buffers {
    capacity: usize,
    features: Data,
    current: Data,
    inner: Option<Data>,
    bias: Option<Bias>,
    output: Data,
}

impl Plan {
    pub(super) fn bias(&self, model: &CudaResidual) -> Result<Option<Bias>, Error> {
        self.bias_len
            .map(|width| Bias::new(model, width))
            .transpose()
    }

    pub(super) fn new(model: &CudaResidual, n: usize) -> Result<Self, Error> {
        let c = model.config;
        let [rows, cols, channels] = c.image;
        let size = |width| {
            n.checked_mul(width)
                .filter(|&x| x <= i32::MAX as usize)
                .ok_or(Error::Dimensions)
        };
        let len = size(rows * cols * c.width)?;
        let in_len = size(rows * cols * channels)?;
        let out_len = size(c.actions + c.values)?;
        let grid = |d: usize| {
            model
                .dnn
                .create_4d_tensor::<f32>(
                    model.mode.format(),
                    [n as i32, d as i32, rows as i32, cols as i32],
                )
                .map_err(|_| Error::Cuda("grid descriptor"))
        };
        let input = grid(channels)?;
        let hidden = grid(c.width)?;
        let select = |x: &Grid, layer: &Layer, hidden_layer: bool| -> Result<_, Error> {
            let op = ConvForward {
                conv: &model.conv,
                x,
                w: &layer.desc,
                y: &hidden,
            };
            let algo = if model.mode == super::Mode::Winograd && hidden_layer {
                Algorithm::CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED
            } else {
                op.pick_algorithm()
                    .map_err(|_| Error::Cuda("convolution selection"))?
            };
            let bytes = op
                .get_workspace_size(algo)
                .map_err(|_| Error::Cuda("convolution storage"))?;
            Ok((algo, bytes))
        };
        let (stem, initial) = select(&input, &model.weights.stem, false)?;
        let (block, repeated) = match model.weights.blocks.first() {
            Some((first, _)) => select(&hidden, first, true)?,
            None => (stem, 0),
        };
        Ok(Self {
            n,
            input,
            hidden,
            stem,
            block,
            bytes: initial.max(repeated).max(1),
            in_len,
            len,
            out_len,
            inner_len: (!model.weights.blocks.is_empty()).then_some(len),
            bias_len: (model.mode == super::Mode::Winograd).then_some(c.width),
        })
    }
}

impl Buffers {
    fn forward(
        &mut self,
        model: &CudaResidual,
        plan: &Plan,
        workspace: &mut CudaSlice<u8>,
    ) -> Result<(), Error> {
        let mut forward = Forward {
            model,
            plan,
            workspace,
            bias: self.bias.as_ref(),
        };
        let activate = |grid: &mut Data, _: Option<&Data>| activation::apply(model, plan, grid);
        forward.run(
            &model.weights.stem,
            &self.features,
            &mut self.current,
            Source::Stem,
            activate,
        )?;
        for (first, second) in &model.weights.blocks {
            let inner = self.inner.as_mut().ok_or(Error::Dimensions)?;
            forward.run(first, &self.current, inner, Source::Hidden, activate)?;
            forward.run(
                second,
                inner,
                &mut self.current,
                Source::Accumulate,
                activate,
            )?;
        }
        let c = model.config;
        let outputs = c.actions + c.values;
        let [r, w, _] = c.image;
        let m = outputs as i32;
        let k = (r * w * c.width) as i32;
        let cfg = GemmConfig {
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_N,
            m,
            n: plan.n as i32,
            k,
            alpha: 1.,
            lda: m,
            ldb: k,
            beta: 0.,
            ldc: m,
        };
        // SAFETY: Read both row-major inputs as transposes for column-major cuBLAS. The packed weights and the active prefixes of the final grid and output contain m*k, k*n and m*n floats respectively. All dimensions passed the checked size bounds and the output has no aliases.
        unsafe {
            model
                .blas
                .gemm(cfg, &model.weights.head, &self.current, &mut self.output)
        }
        .map_err(|_| Error::Cuda("output matrix product"))
    }

    fn new(model: &CudaResidual, plan: &Plan) -> Result<Self, Error> {
        let data = |count| {
            model
                .stream
                .alloc_zeros(count)
                .map_err(|_| Error::Cuda("grid allocation"))
        };
        Ok(Self {
            capacity: plan.n,
            features: data(plan.in_len)?,
            current: data(plan.len)?,
            inner: plan.inner_len.map(data).transpose()?,
            bias: plan.bias(model)?,
            output: data(plan.out_len)?,
        })
    }

    fn run(
        &mut self,
        model: &CudaResidual,
        observations: &[f32],
        plan: &Plan,
        workspace: &mut CudaSlice<u8>,
    ) -> Result<Vec<f32>, Error> {
        debug_assert_eq!(observations.len(), plan.in_len);
        debug_assert!(self.capacity >= plan.n && workspace.len() >= plan.bytes);
        model
            .stream
            .memcpy_htod(observations, &mut self.features)
            .map_err(|_| Error::Cuda("input upload"))?;
        self.forward(model, plan, workspace)?;
        let c = model.config;
        let outputs = c.actions + c.values;
        let mut scores = model
            .stream
            .clone_dtoh(&self.output.slice(..plan.out_len))
            .map_err(|_| Error::Cuda("score readback"))?;
        if scores.iter().any(|v| !v.is_finite()) {
            return Err(Error::Output);
        }
        for row in scores.chunks_exact_mut(outputs) {
            for value in row.iter_mut().skip(c.actions) {
                *value = value.tanh();
            }
        }
        Ok(scores)
    }
}

#[cfg(test)]
fn tiny_model() -> Result<CudaResidual, Error> {
    let config = crate::ResidualConfig {
        image: [1; 3],
        width: 1,
        blocks: 0,
        actions: 1,
        values: 1,
    };
    let weights = [0., 0., 0., 0., 1., 0., 0., 0., 0., 2., -1.];
    CudaResidual::from_weights(config, &weights, 0)
}

#[cfg(test)]
#[test]
fn varying_batches_share_device_storage_and_limit_retained_shapes() -> Result<(), Error> {
    let mut model = tiny_model()?;
    let largest = SHAPES + 2;
    let mut capacity = 0;
    for n in [2, 1, largest, 1, 2, largest]
        .into_iter()
        .chain((1..=largest).rev())
    {
        let observations = (0..n).map(|i| (i + n) as f32 / 64.).collect::<Vec<_>>();
        let scores = model.predict(&observations)?;
        assert_eq!(scores.len(), n * 2);
        for (&row, x) in scores.as_chunks::<2>().0.iter().zip(observations) {
            assert_eq!(row, [2. * x, (-x).tanh()]);
        }
        let cache = model.cache.borrow();
        capacity = capacity.max(n);
        assert_eq!(
            cache.storage.as_ref().map(|s| s.buffers.capacity),
            Some(capacity)
        );
        assert!(cache.plans.len() <= SHAPES);
        assert!(cache.plans.iter().any(|p| p.n == n));
    }
    assert_eq!(model.cache.borrow().plans.len(), SHAPES);
    // Poison the inactive tail. Neither evaluation nor the finite check may read it on the next request.
    assert_eq!(model.predict(&[1., f32::MAX]), Err(Error::Output));
    assert_eq!(model.predict(&[0.5])?, [1., (-0.5f32).tanh()]);
    model.clear_cache();
    assert!(model.cache.borrow().storage.is_none());
    assert!(model.cache.borrow().plans.is_empty());
    assert_eq!(model.predict(&[1.])?, [2., (-1f32).tanh()]);
    Ok(())
}

#[cfg(test)]
#[test]
fn allocation_failures_leave_no_partial_batch_and_allow_smaller_retries() -> Result<(), Error> {
    let model = tiny_model()?;
    model.predict(&[0.5])?;
    let mut plan = Plan::new(&model, 4)?;
    let scratch = |n| {
        model
            .stream
            .alloc_zeros(n)
            .map_err(|_| Error::Cuda("test allocation"))
    };
    let mut cache = model.cache.borrow_mut();
    let slot = &mut cache.storage;
    plan.bytes = slot.as_ref().unwrap().workspace.len() + 1;
    let fail = || Err(Error::Cuda("injected failure"));
    assert!(Storage::reserve(slot, &plan, fail, || scratch(plan.bytes)).is_err());
    assert!(slot.is_none());
    // Model a high workspace peak, then a higher grid peak. Neither reservation should require both historical maxima under pressure.
    let attempts = std::cell::Cell::new(0);
    let first = || {
        attempts.set(attempts.get() + 1);
        attempts.get() == 1
    };
    *slot = Some(Storage {
        buffers: Buffers::new(&model, &Plan::new(&model, 2)?)?,
        workspace: scratch(plan.bytes + 1)?,
    });
    let grown = Storage::reserve(
        slot,
        &plan,
        || {
            if first() {
                fail()
            } else {
                Buffers::new(&model, &plan)
            }
        },
        || scratch(plan.bytes),
    )?;
    assert_eq!(attempts.get(), 2);
    assert_eq!(grown.buffers.capacity, 4);
    assert_eq!(grown.workspace.len(), plan.bytes);
    let mut smaller = Plan::new(&model, 2)?;
    smaller.bytes = plan.bytes + 1;
    attempts.set(0);
    let shrunk = Storage::reserve(
        slot,
        &smaller,
        || Buffers::new(&model, &smaller),
        || {
            if first() {
                Err(Error::Cuda("injected failure"))
            } else {
                scratch(smaller.bytes)
            }
        },
    )?;
    assert_eq!(attempts.get(), 2);
    assert_eq!(shrunk.buffers.capacity, 2);
    assert_eq!(shrunk.workspace.len(), smaller.bytes);
    smaller.bytes += 1;
    assert!(
        Storage::reserve(
            slot,
            &smaller,
            || Buffers::new(&model, &smaller),
            || Err(Error::Cuda("injected failure"))
        )
        .is_err()
    );
    assert!(slot.is_none());
    drop(cache);
    assert_eq!(model.predict(&[0.5])?, [1., (-0.5f32).tanh()]);
    Ok(())
}

#[cfg(test)]
#[test]
fn combined_relu_matches_split_layers_after_a_poisoned_batch() -> Result<(), Error> {
    let c = crate::ResidualConfig {
        image: [8, 8, 2],
        width: 64,
        blocks: 2,
        actions: 5,
        values: 1,
    };
    let data = |n| {
        (0..n)
            .map(|i| ((37 * i % 103) as f32 - 51.) / 1024.)
            .collect::<Vec<_>>()
    };
    let model = CudaResidual::from_weights_winograd(c, &data(c.parameters()?), 0)?;
    let plan = Plan::new(&model, 17)?;
    let mut scratch = model
        .stream
        .alloc_zeros(plan.bytes)
        .map_err(|_| Error::Cuda("testing convolution"))?;
    let mut grids = Buffers::new(&model, &plan)?;
    let bias = grids.bias.take().unwrap();
    let input = data(plan.in_len);
    let expected = grids.run(&model, &input, &plan, &mut scratch)?;
    grids.bias = Some(bias);
    // The merged path aliases z with y. With beta zero it must overwrite
    // the previous contents even if an earlier prediction was invalid.
    let poisoned = vec![f32::NAN; input.len()];
    assert_eq!(
        grids.run(&model, &poisoned, &plan, &mut scratch),
        Err(Error::Output)
    );
    for n in [1, 9, plan.n] {
        let active = Plan::new(&model, n)?;
        if scratch.len() < active.bytes {
            scratch = model
                .stream
                .alloc_zeros(active.bytes)
                .map_err(|_| Error::Cuda("testing convolution"))?;
        }
        let got = grids.run(&model, &input[..active.in_len], &active, &mut scratch)?;
        assert_eq!(got.len(), active.out_len);
        for (x, y) in got.iter().zip(&expected) {
            assert!((x - y).abs() < 1e-5 * y.abs().max(1.), "{x} vs {y}");
        }
    }
    Ok(())
}
