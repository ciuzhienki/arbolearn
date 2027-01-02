//! Share the forward pass between inference and training. For in-place activation
//! the two cuDNN parameters share a device address. Each Rust reference
//! passed to cudarc names a separate, non-owning address descriptor.

use super::{
    ActivationForward, Algorithm, ConvForward, CudaResidual, CudaSlice, Data, Error, Grid, Plan,
};
use crate::_residual::RESIDUAL_SCALE;
use cudarc::cudnn::{ConvBiasActivationForward, sys::cudnnStatus_t::*};
use cudarc::driver::{
    CudaStream, DevicePtr, DevicePtrMut, DeviceSlice, SyncOnDrop, sys::CUdeviceptr,
};
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Address<'a> {
    ptr: CUdeviceptr,
    len: usize,
    stream: &'a Arc<CudaStream>,
}

impl DeviceSlice<f32> for Address<'_> {
    fn len(&self) -> usize {
        self.len
    }

    fn stream(&self) -> &Arc<CudaStream> {
        self.stream
    }
}

impl DevicePtr<f32> for Address<'_> {
    fn device_ptr<'a>(&'a self, stream: &'a CudaStream) -> (CUdeviceptr, SyncOnDrop<'a>) {
        assert!(std::ptr::eq(stream, self.stream.as_ref()));
        (self.ptr, SyncOnDrop::Record(None))
    }
}

impl DevicePtrMut<f32> for Address<'_> {
    fn device_ptr_mut<'a>(&'a mut self, stream: &'a CudaStream) -> (CUdeviceptr, SyncOnDrop<'a>) {
        self.device_ptr(stream)
    }
}

// Inference updates the skip grid in place. Training needs the original
// grid for the reverse pass, so the residual has its own read guard.
#[derive(Clone, Copy)]
pub(in crate::_residual::cuda) enum Source<'a> {
    Stem,
    Hidden,
    Accumulate,
    Residual(&'a Data),
}

pub(in crate::_residual::cuda) struct Forward<'a> {
    pub model: &'a CudaResidual,
    pub plan: &'a Plan,
    pub workspace: &'a mut CudaSlice<u8>,
    pub bias: Option<&'a Bias>,
}

impl Forward<'_> {
    pub fn run(
        &mut self,
        layer: &super::Layer,
        input: &Data,
        output: &mut Data,
        source: Source<'_>,
        finish: impl FnOnce(&mut Data, Option<&Data>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let plan = self.plan;
        let (x, algo, len) = if matches!(source, Source::Stem) {
            (&plan.input, plan.stem, plan.in_len)
        } else {
            (&plan.hidden, plan.block, plan.len)
        };
        let skip = match source {
            Source::Residual(z) => Some(z),
            _ => None,
        };
        if input.len() < len
            || output.len() < plan.len
            || skip.is_some_and(|z| z.len() < plan.len)
            || self.workspace.len() < plan.bytes
        {
            return Err(Error::Dimensions);
        }
        let op = ConvForward {
            conv: &self.model.conv,
            x,
            w: &layer.desc,
            y: &plan.hidden,
        };
        // SAFETY: The plan describes these active prefixes, the layer owns
        // the matching filter, and the workspace covers the algorithm.
        // The output is exclusive, including when it holds the skip input.
        if let Some(bias) = self.bias
            && unsafe {
                bias.fuse(
                    self.model,
                    &op,
                    algo,
                    source,
                    self.workspace,
                    input,
                    &layer.data,
                    output,
                )?
            }
        {
            return Ok(());
        }
        // In the separate training path the activation kernel adds the skip.
        let scale = if matches!(source, Source::Accumulate) {
            (RESIDUAL_SCALE, 1.)
        } else {
            (1., 0.)
        };
        // SAFETY: Same descriptors, guards and active prefixes as above.
        unsafe {
            op.launch(
                algo,
                Some(&mut *self.workspace),
                scale,
                input,
                &layer.data,
                output,
            )
        }
        .map_err(|_| Error::Cuda("convolution"))?;
        finish(output, skip)
    }
}

// cuDNN 9 allows the residual and destination to share storage. Restrict
// these adapters to the launch scope with the owning slices still borrowed.
pub(in crate::_residual::cuda) struct Bias {
    desc: Grid,
    pub(super) zeros: Data,
}

impl Bias {
    pub(super) fn new(model: &CudaResidual, width: usize) -> Result<Self, Error> {
        let desc = model
            .dnn
            .create_4d_tensor::<f32>(model.mode.format(), [1, width as i32, 1, 1])
            .map_err(|_| Error::Cuda("zero bias descriptor"))?;
        let zeros = model
            .stream
            .alloc_zeros(width)
            .map_err(|_| Error::Cuda("zero bias allocation"))?;
        Ok(Self { desc, zeros })
    }

    /// # Safety
    ///
    /// The model, zero bias and convolution must belong to the same plan.
    /// The workspace and three slices must satisfy ConvForward::launch.
    #[allow(clippy::too_many_arguments)]
    unsafe fn fuse(
        &self,
        model: &CudaResidual,
        op: &ConvForward<'_, f32, f32, f32>,
        algo: Algorithm,
        source: Source<'_>,
        workspace: &mut CudaSlice<u8>,
        input: &Data,
        filter: &Data,
        output: &mut Data,
    ) -> Result<bool, Error> {
        let forward = ConvBiasActivationForward {
            act: &model.relu,
            conv: op.conv,
            x: op.x,
            w: op.w,
            y: op.y,
            z: op.y,
            bias: &self.desc,
        };
        let stream = &model.stream;
        let len = output.len();
        let (ptr, _write) = output.device_ptr_mut(stream);
        let mut y = Address { ptr, len, stream };
        let residual = match source {
            Source::Residual(data) => Some((data.device_ptr(stream), data.len())),
            _ => None,
        };
        let z = match &residual {
            Some(((ptr, _guard), elements)) => Address {
                ptr: *ptr,
                len: *elements,
                stream,
            },
            None => y,
        };
        let scale = match source {
            Source::Stem | Source::Hidden => (1., 0.),
            Source::Accumulate | Source::Residual(_) => (RESIDUAL_SCALE, 1.),
        };
        let (ptr, _read_input) = input.device_ptr(stream);
        let x = Address {
            ptr,
            len: input.len(),
            stream,
        };
        let (ptr, _read_bias) = self.zeros.device_ptr(stream);
        let b = Address {
            ptr,
            len: self.zeros.len(),
            stream,
        };

        // SAFETY: As for the separate convolution in Buffers::forward,
        // the plan describes active prefixes of disjoint input and output
        // grids. The residual has the same descriptor as y. Both may share
        // a grid under cudnnConvolutionBiasActivationForward. The bias is
        // one zero per channel. All access guards outlive the launch.
        match unsafe { forward.launch(algo, Some(workspace), scale, &x, filter, &z, &b, &mut y) } {
            Ok(()) => Ok(true),
            // On T4 the standalone WINOGRAD_NONFUSED kernel can return
            // finite values even for a grid full of NaNs. Never substitute
            // it when the combined operation is unavailable.
            Err(_) if algo == Algorithm::CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED => {
                Err(Error::Cuda("Winograd convolution with ReLU"))
            }
            Err(err) => match err.0 {
                CUDNN_STATUS_NOT_SUPPORTED
                | CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN
                | CUDNN_STATUS_NOT_SUPPORTED_SHAPE
                | CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE
                | CUDNN_STATUS_NOT_SUPPORTED_LAYOUT => Ok(false),
                _ => Err(Error::Cuda("convolution with ReLU")),
            },
        }
    }
}

pub(super) fn apply(model: &CudaResidual, plan: &Plan, grid: &mut Data) -> Result<(), Error> {
    // Keep this adapter local. The single outer write guard orders all
    // prior reads and writes, then records completion for both accesses.
    if grid.len() < plan.len {
        return Err(Error::Dimensions);
    }
    let op = ActivationForward {
        act: &model.relu,
        x: &plan.hidden,
        y: &plan.hidden,
    };
    let stream = &model.stream;
    let (ptr, _write) = grid.device_ptr_mut(stream);
    let input = Address {
        ptr,
        len: plan.len,
        stream,
    };
    let mut output = input;
    // SAFETY: cudnnActivationForward permits identical addresses when
    // the descriptors and strides match. Both descriptors are plan.hidden.
    // The checked f32 prefix stays exclusively borrowed through the launch
    // on the handle's stream, including during graph capture.
    unsafe { op.launch((1., 0.), &input, &mut output) }.map_err(|_| Error::Cuda("ReLU"))
}

#[test]
fn same_grid_matches_distinct_activation_buffers_and_preserves_the_tail() -> Result<(), Error> {
    let model = super::tiny_model()?;
    let s = &model.stream;
    let data = [
        0.,
        -0.,
        f32::from_bits(1),
        -2.,
        f32::MIN,
        f32::MAX,
        1.,
        -4.,
        -11.,
    ];
    let load = || {
        s.clone_htod(&data)
            .map_err(|_| Error::Cuda("loading activations"))
    };
    let mut actual = load()?;
    let source = load()?;
    let mut expected = load()?;
    let n = data.len() - 1;
    let plan = Plan::new(&model, n)?;
    let op = ActivationForward {
        act: &model.relu,
        x: &plan.hidden,
        y: &plan.hidden,
    };
    // SAFETY: The two independent grids have the required f32 prefix.
    unsafe { op.launch((1., 0.), &source, &mut expected) }
        .map_err(|_| Error::Cuda("reference activation"))?;
    apply(&model, &plan, &mut actual)?;
    let read = |x: &Data| {
        s.clone_dtoh(x)
            .map_err(|_| Error::Cuda("reading activations"))
    };
    let values = read(&actual)?;
    assert_eq!(values.last(), data.last());
    assert!(
        values
            .into_iter()
            .map(f32::to_bits)
            .eq(read(&expected)?.into_iter().map(f32::to_bits))
    );
    let large = Plan::new(&model, data.len() + 1)?;
    assert_eq!(apply(&model, &large, &mut actual), Err(Error::Dimensions));
    Ok(())
}

#[test]
fn winograd_detects_overflow_and_recovers_on_finite_input() -> Result<(), Error> {
    let c = crate::ResidualConfig {
        image: [8, 8, 2],
        width: 64,
        blocks: 2,
        actions: 5,
        values: 1,
    };
    let model = CudaResidual::from_weights_winograd(c, &vec![2.; c.parameters()?], 0)?;
    assert_eq!(model.predict(&vec![f32::MAX; 17 * 128]), Err(Error::Output));
    assert_eq!(model.predict(&[0.; 128])?, [0.; 6]);
    Ok(())
}
