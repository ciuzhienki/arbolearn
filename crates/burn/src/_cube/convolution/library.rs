//! One full-precision cuDNN convolution on the caller's stream.

pub(super) mod symbols;
use super::{Geometry, Pass, error};
use cubecl::server::ServerError;
use cudarc::cudnn::sys::{
    self, cudnnConvolutionBwdDataAlgo_t as Dx, cudnnConvolutionBwdFilterAlgo_t as Dw,
    cudnnConvolutionFwdAlgo_t as Fwd, cudnnDeterminism_t::CUDNN_DETERMINISTIC,
    cudnnMathType_t::CUDNN_DEFAULT_MATH, cudnnStatus_t::CUDNN_STATUS_SUCCESS,
};
use cudarc::cudnn::{
    result,
    sys::{
        cudnnConvolutionBwdDataAlgo_t::CUDNN_CONVOLUTION_BWD_DATA_ALGO_1 as DATA,
        cudnnConvolutionBwdFilterAlgo_t::CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1 as FILTER,
        cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM as FORWARD,
        cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION, cudnnConvolutionStruct,
        cudnnDataType_t::CUDNN_DATA_FLOAT, cudnnFilterStruct, cudnnHandle_t,
        cudnnMathType_t::CUDNN_FMA_MATH, cudnnTensorFormat_t::CUDNN_TENSOR_NCHW, cudnnTensorStruct,
    },
};
use std::{ffi::c_void, ptr};

#[derive(Clone, Copy, Debug)]
enum Algorithm {
    Forward(Fwd),
    Data(Dx),
    Filter(Dw),
}

// Select from the vendor's ranking without executing a trial convolution.
// This is also safe when creating a new plan during graph capture.
fn eligible(
    status: sys::cudnnStatus_t,
    mode: sys::cudnnMathType_t,
    determinism: sys::cudnnDeterminism_t,
) -> bool {
    // The descriptor retains FMA math even when a default engine is eligible.
    status == CUDNN_STATUS_SUCCESS
        && determinism == CUDNN_DETERMINISTIC
        && matches!(mode, CUDNN_DEFAULT_MATH | CUDNN_FMA_MATH)
}

macro_rules! ranked {
    ($call:ident, $item:ident, $unused:expr, $($arg:expr),+) => {{
        // Initialize all enum and reserved fields, including unused rows.
        // The bound leaves room for two modes of the eight forward algorithms.
        let mut rows = [sys::$item {
            algo: $unused, status: sys::cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED,
            time: 0., memory: 0, determinism: sys::cudnnDeterminism_t::CUDNN_NON_DETERMINISTIC,
            mathType: CUDNN_FMA_MATH, reserved: [0;3],
        };16];
        let mut count = 0;
        result::$call($($arg),+, rows.len() as i32, &mut count, rows.as_mut_ptr()).ok()?;
        rows.get(..usize::try_from(count).ok()?)?.iter()
            .find(|p| eligible(p.status,p.mathType,p.determinism))?.algo
    }};
}

// Take ownership before the first fallible setter or workspace query.
struct Descriptor<T> {
    raw: *mut T,
    destroy: unsafe fn(*mut T) -> result::CudnnResult<()>,
}

impl<T> Descriptor<T> {
    /// # Safety
    /// A non-null pointer must be a fresh descriptor owned by the caller.
    /// Its matching destructor must accept it even before configuration.
    unsafe fn own(
        raw: *mut T,
        destroy: unsafe fn(*mut T) -> result::CudnnResult<()>,
    ) -> Option<Self> {
        if raw.is_null() {
            return None;
        }
        Some(Self { raw, destroy })
    }
}

impl<T> Drop for Descriptor<T> {
    fn drop(&mut self) {
        // SAFETY: The unique owner holds the matching destructor from creation.
        let _ = unsafe { (self.destroy)(self.raw) };
    }
}

fn tensor(dims: [i32; 4]) -> Option<Descriptor<cudnnTensorStruct>> {
    // SAFETY: The fresh descriptor and its matching destructor stay together through configuration.
    unsafe {
        let tensor = Descriptor::own(
            result::create_tensor_descriptor().ok()?,
            result::destroy_tensor_descriptor,
        )?;
        result::set_tensor4d_descriptor(tensor.raw, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, dims)
            .ok()?;
        Some(tensor)
    }
}

pub(super) struct Plan {
    input: Descriptor<cudnnTensorStruct>,
    filter: Descriptor<cudnnFilterStruct>,
    output: Descriptor<cudnnTensorStruct>,
    conv: Descriptor<cudnnConvolutionStruct>,
    algorithm: Algorithm,
    bytes: usize,
}

impl Plan {
    /// # Safety
    /// The caller must hold a live cuDNN handle in the current CUDA context.
    pub(super) unsafe fn new(handle: cudnnHandle_t, shape: Geometry, pass: Pass) -> Option<Self> {
        let [n, c, h, w] = shape.input;
        let [k, channels, kh, kw] = shape.filter;
        let [batch, maps, oh, ow] = shape.output;
        let [ph, pw] = shape.padding;
        let extent = |size: i32, pad: i32, kernel: i32| {
            i64::from(size) + 2 * i64::from(pad) - i64::from(kernel) + 1
        };
        if handle.is_null()
            || [shape.input, shape.filter, shape.output]
                .into_iter()
                .flatten()
                .any(|v| v <= 0)
            || ph < 0
            || pw < 0
            || (n, c, k) != (batch, channels, maps)
            || extent(h, ph, kh) != i64::from(oh)
            || extent(w, pw, kw) != i64::from(ow)
        {
            return None;
        }
        let input = tensor(shape.input)?;
        let output = tensor(shape.output)?;
        // SAFETY: Each new descriptor immediately acquires its matching destructor.
        // The handle and all four descriptors stay live through the workspace query.
        let (filter, conv, algorithm, bytes) = unsafe {
            let filter = Descriptor::own(
                result::create_filter_descriptor().ok()?,
                result::destroy_filter_descriptor,
            )?;
            result::set_filter4d_descriptor(
                filter.raw,
                CUDNN_DATA_FLOAT,
                CUDNN_TENSOR_NCHW,
                shape.filter,
            )
            .ok()?;
            let conv = Descriptor::own(
                result::create_convolution_descriptor().ok()?,
                result::destroy_convolution_descriptor,
            )?;
            result::set_convolution2d_descriptor(
                conv.raw,
                ph,
                pw,
                1,
                1,
                1,
                1,
                CUDNN_CROSS_CORRELATION,
                CUDNN_DATA_FLOAT,
            )
            .ok()?;
            result::set_convolution_group_count(conv.raw, 1).ok()?;
            result::set_convolution_math_type(conv.raw, CUDNN_FMA_MATH).ok()?;
            let (x, w, y, op) = (input.raw, filter.raw, output.raw, conv.raw);
            let algorithm = match pass {
                Pass::Forward => Algorithm::Forward(ranked!(
                    get_convolution_forward_algorithm,
                    cudnnConvolutionFwdAlgoPerf_t,
                    FORWARD,
                    handle,
                    x,
                    w,
                    op,
                    y
                )),
                Pass::Data => Algorithm::Data(ranked!(
                    get_convolution_backward_data_algorithm,
                    cudnnConvolutionBwdDataAlgoPerf_t,
                    DATA,
                    handle,
                    w,
                    y,
                    op,
                    x
                )),
                Pass::Filter => Algorithm::Filter(ranked!(
                    get_convolution_backward_filter_algorithm,
                    cudnnConvolutionBwdFilterAlgoPerf_t,
                    FILTER,
                    handle,
                    x,
                    y,
                    op,
                    w
                )),
            };
            let bytes = match algorithm {
                Algorithm::Forward(a) => {
                    result::get_convolution_forward_workspace_size(handle, x, w, op, y, a)
                }
                Algorithm::Data(a) => {
                    result::get_convolution_backward_data_workspace_size(handle, w, y, op, x, a)
                }
                Algorithm::Filter(a) => {
                    result::get_convolution_backward_filter_workspace_size(handle, x, y, op, w, a)
                }
            }
            .ok()?;
            (filter, conv, algorithm, bytes)
        };
        if bytes > isize::MAX as usize {
            return None;
        }
        Some(Self {
            input,
            filter,
            output,
            conv,
            algorithm,
            bytes,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    /// # Safety
    /// The caller binds the handle to the execution stream in the original context.
    /// Buffers must match the descriptors and stay live until the stream finishes.
    /// The destination and scratch must be writable and disjoint from each other and both inputs.
    /// Scratch must cover at least `self.bytes()` bytes.
    pub(super) unsafe fn launch(
        &self,
        handle: cudnnHandle_t,
        x: *mut c_void,
        w: *mut c_void,
        y: *mut c_void,
        scratch: *mut c_void,
    ) -> Result<(), ServerError> {
        if handle.is_null()
            || x.is_null()
            || w.is_null()
            || y.is_null()
            || (self.bytes != 0 && scratch.is_null())
        {
            return Err(error("missing cuDNN convolution handle or buffer"));
        }
        let scratch = if self.bytes == 0 {
            ptr::null_mut()
        } else {
            scratch
        };
        let alpha = ptr::from_ref(&1.0_f32).cast();
        let beta = ptr::from_ref(&0.0_f32).cast();
        let (xd, wd, yd) = (self.input.raw, self.filter.raw, self.output.raw);
        let op = self.conv.raw;
        let bytes = self.bytes;
        // SAFETY: The caller supplies live device buffers and the bound handle.
        // The plan owns the queried descriptors. cuDNN reads both host scalars during submission.
        unsafe {
            match self.algorithm {
                Algorithm::Forward(a) => result::convolution_forward(
                    handle, alpha, xd, x, wd, w, op, a, scratch, bytes, beta, yd, y,
                ),
                Algorithm::Data(a) => result::convolution_backward_data(
                    handle, alpha, wd, w, yd, y, op, a, scratch, bytes, beta, xd, x,
                ),
                Algorithm::Filter(a) => result::convolution_backward_filter(
                    handle, alpha, xd, x, yd, y, op, a, scratch, bytes, beta, wd, w,
                ),
            }
        }
        .map_err(|_| {
            error(match self.algorithm {
                Algorithm::Forward(_) => "cuDNN forward convolution failed",
                Algorithm::Data(_) => "cuDNN input gradient failed",
                Algorithm::Filter(_) => "cuDNN filter gradient failed",
            })
        })
    }
}

#[test]
fn ranking_excludes_failed_nondeterministic_and_reduced_precision_engines() {
    use sys::{cudnnDeterminism_t::CUDNN_NON_DETERMINISTIC, cudnnMathType_t::*, cudnnStatus_t::*};
    for mode in [CUDNN_DEFAULT_MATH, CUDNN_FMA_MATH] {
        assert!(eligible(CUDNN_STATUS_SUCCESS, mode, CUDNN_DETERMINISTIC));
        assert!(!eligible(
            CUDNN_STATUS_NOT_SUPPORTED,
            mode,
            CUDNN_DETERMINISTIC
        ));
        assert!(!eligible(
            CUDNN_STATUS_SUCCESS,
            mode,
            CUDNN_NON_DETERMINISTIC
        ));
    }
    for mode in [CUDNN_TENSOR_OP_MATH, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION] {
        assert!(!eligible(CUDNN_STATUS_SUCCESS, mode, CUDNN_DETERMINISTIC));
    }
}
