//! F32 products on the CUDA service thread. Inputs and outputs stay on the
//! CubeCL allocator, including when this operation is recorded in a graph.
use super::Import;
use super::vendor::{Buffers, Server, error};
use burn::backend::{Cuda, DType, ops::FloatTensorOps, tensor::FloatTensor};
use burn_cubecl::tensor::CubeTensor;
use cubecl::server::{MemoryLayoutDescriptor, ServerError};
use cubecl_common::{device::ServiceId, device_handle::DeviceHandle};
use cubecl_environment::stream::StreamId;
use cudarc::{
    cublas::{result, sys::*},
    driver::{CudaContext, sys::CUstream},
};
use std::{cell::RefCell, sync::Arc};

#[cfg(feature = "cube-lt")]
mod affine;

type Matrix = FloatTensor<Cuda>;
struct Blas {
    service: ServiceId,
    context: Arc<CudaContext>,
    handle: cublasHandle_t,
    #[cfg(feature = "cube-lt")]
    dense: Option<affine::Handle>,
}

impl Drop for Blas {
    fn drop(&mut self) {
        // The last device used by the service may be different by now.
        if self.context.bind_to_thread().is_ok() {
            // SAFETY: the service thread exclusively owns the handle in this context.
            let _ = unsafe { result::destroy_handle(self.handle) };
            #[cfg(feature = "cube-lt")]
            drop(self.dense.take());
        } else {
            // As for the raw handle above, do not destroy a library
            // handle on a foreign context during CUDA shutdown.
            #[cfg(feature = "cube-lt")]
            std::mem::forget(self.dense.take());
        }
    }
}

thread_local! {
    // The service serializes submissions. Retain one handle per service
    // context on its worker, independent of user threads and stream churn.
    static HANDLES: RefCell<Vec<Blas>> = const {RefCell::new(Vec::new())};
}

fn submit(
    service: ServiceId,
    stream: CUstream,
    recording: bool,
    work: impl FnOnce(&Blas) -> Result<(), ServerError>,
) -> Result<(), ServerError> {
    HANDLES.with_borrow_mut(|handles| {
        let blas = if let Some(blas) = handles.iter().find(|b| b.service == service) {
            blas
        } else {
            if recording {
                return Err(error("warm up cuBLAS before CUDA graph recording"));
            }
            let context = super::vendor::context(service, stream)?;
            let blas = Blas {
                service,
                context,
                handle: result::create_handle().map_err(|_| error("creating cuBLAS"))?,
                #[cfg(feature = "cube-lt")]
                dense: affine::Handle::new(),
            };
            handles.push(blas);
            handles
                .last()
                .ok_or_else(|| error("retaining cuBLAS handle"))?
        };
        // Do not cache stream addresses (CUDA may recycle them) or query
        // cuStreamGetId while recording (invalidates stream capture).
        // SAFETY: resource resolution made this context current. Bind the
        // live stream on every submission and use the library's default
        // workspace pool, which supports overlapping streams.
        unsafe { result::set_stream(blas.handle, stream.cast()) }
            .map_err(|_| error("binding cuBLAS stream"))?;
        work(blas)
    })
}

#[derive(Clone, Copy)]
struct Layout {
    transposed: bool,
    pitch: i32,
}

// Only leading dimension and the visible extent constrain these row-major
// matrices and their transposes. A view can include extra padding after
// its last element, or end exactly there without a final pitch of padding.
fn layout(x: &CubeTensor, rows: usize, cols: usize) -> Option<Layout> {
    if x.dtype != DType::F32
        || x.qparams.is_some()
        || x.meta.is_tiled()
        || x.meta.shape().as_slice() != [rows, cols]
    {
        return None;
    }
    let strides: &[usize] = x.meta.strides();
    let (transposed, pitch, height, width) = match strides {
        [ld, 1] if *ld >= cols => (false, *ld, rows, cols),
        [1, ld] if *ld >= rows => (true, *ld, cols, rows),
        _ => return None,
    };
    super::f32_extent(
        height,
        width,
        pitch,
        x.handle.size(),
        x.handle.offset_start.unwrap_or(0),
        x.handle.offset_end.unwrap_or(0),
    )?;
    Some(Layout {
        transposed,
        pitch: i32::try_from(pitch).ok()?,
    })
}

struct Product {
    dims: [i32; 3],
    layouts: [Layout; 3],
    buffers: Buffers,
    activation: Option<bool>,
}

impl Product {
    // A rejected epilogue heuristic is the only reason to return false.
    // Resource or launch failures poison the output via ExecuteScope.
    fn launch(self, server: &mut Server, id: StreamId) -> bool {
        let submitted = std::cell::Cell::new(true);
        let Self {
            dims: [m, k, n],
            layouts: [a, b, c],
            buffers,
            activation,
        } = self;
        #[cfg(not(feature = "cube-lt"))]
        debug_assert!(activation.is_none());
        buffers.launch::<Product>(server, id, |p| {
            let op = |v: Layout| {
                if v.transposed {
                    cublasOperation_t::CUBLAS_OP_T
                } else {
                    cublasOperation_t::CUBLAS_OP_N
                }
            };
            submit(p.service, p.stream, p.recording, |blas| {
                #[cfg(feature = "cube-lt")]
                if let (Some(v), Some(relu)) = (p.extra, activation) {
                    let Some(handle) = &blas.dense else {
                        submitted.set(false);
                        return Ok(());
                    };
                    let projection = affine::Affine {
                        dims: [m, k, n],
                        layouts: [a, b, c],
                        input: p.left,
                        weight: p.right,
                        bias: v,
                        out: p.out,
                        relu,
                    };
                    // SAFETY: product checks all F32 layouts, including
                    // bias. Resource guards cover the complete submission.
                    submitted.set(unsafe { projection.launch(handle, p.stream) }?);
                    return Ok(());
                }
                let handle = blas.handle;
                // Binding a stream resets the library's workspace. Set it
                // afterwards on every call, including all warmup passes.
                if p.bytes > 0 {
                    // SAFETY: this recording owns the aligned allocation
                    // on the current stream through its last replay.
                    unsafe { cublasSetWorkspace_v2(handle, p.scratch, p.bytes) }
                        .result()
                        .map_err(|_| error("binding cuBLAS workspace"))?;
                }
                let (alpha, beta) = (1.0f32, 0.0f32);
                // SAFETY: layout checked the F32 spans and leading
                // dimensions. The fresh output cannot alias either
                // input. cuBLAS treats row-major C as column-major
                // C^T = B^T A^T. Host coefficients are consumed here.
                unsafe {
                    result::gemm_ex(
                        handle,
                        op(b),
                        op(a),
                        n,
                        m,
                        k,
                        (&alpha as *const f32).cast(),
                        p.right,
                        cudaDataType::CUDA_R_32F,
                        b.pitch,
                        p.left,
                        cudaDataType::CUDA_R_32F,
                        a.pitch,
                        (&beta as *const f32).cast(),
                        p.out,
                        cudaDataType::CUDA_R_32F,
                        c.pitch,
                        cublasComputeType_t::CUBLAS_COMPUTE_32F_PEDANTIC,
                        cublasGemmAlgo_t::CUBLAS_GEMM_DFALT,
                    )
                }
                .map_err(|_| error("cuBLAS F32 product"))
            })
        });
        submitted.get()
    }
}

fn product(x: &Matrix, y: &Matrix) -> Option<Matrix> {
    project(x, y, None)
}

fn project(x: &Matrix, y: &Matrix, bias: Option<(&Matrix, bool)>) -> Option<Matrix> {
    let a = Cuda::eager(x.clone())?;
    let b = Cuda::eager(y.clone())?;
    let &[m, k] = a.meta.shape().as_slice() else {
        return None;
    };
    let &[inner, n] = b.meta.shape().as_slice() else {
        return None;
    };
    if k != inner
        || [m, k, n].contains(&0)
        || a.device != b.device
        || !matches!(a.device, burn_cubecl::CubeDevice::Cuda(_))
    {
        return None;
    }
    let dims = [
        i32::try_from(m).ok()?,
        i32::try_from(k).ok()?,
        i32::try_from(n).ok()?,
    ];
    let l = layout(&a, m, k)?;
    let r = layout(&b, k, n)?;
    let bias = if let Some((tensor, relu)) = bias {
        let t = Cuda::eager(tensor.clone())?;
        let strides: &[usize] = t.meta.strides();
        if l.transposed
            || r.transposed
            || t.device != a.device
            || t.dtype != DType::F32
            || t.qparams.is_some()
            || t.meta.is_tiled()
            || t.meta.shape().as_slice() != [n]
            || strides != [1]
            || !t.handle.offset_start.unwrap_or_default().is_multiple_of(4)
            || t.handle.size_in_used() < u64::try_from(n.checked_mul(size_of::<f32>())?).ok()?
            || t.handle.service != a.handle.service
        {
            return None;
        }
        Some((t.handle.binding(), relu))
    } else {
        None
    };
    m.checked_mul(n)?.checked_mul(size_of::<f32>())?;
    let (c, base) = super::vendor::destination(
        &a,
        MemoryLayoutDescriptor::optimized([m, n].into(), size_of::<f32>()),
    )?;
    let dest = layout(&c, m, n)?;
    let stream = StreamId::current();
    let device = DeviceHandle::<Server>::new(c.handle.service.device);
    let bindings = [a, b, c.clone()].map(|v| v.handle.binding());
    if dest.transposed
        || c.handle.stream != stream
        || bindings.iter().any(|v| v.service != device.service_id())
    {
        return None;
    }
    #[cfg(feature = "cuda-graph")]
    let scratch = bias
        .is_none()
        .then(|| crate::_capture::workspace::request(&c, 4 * 1024 * 1024 + 255))
        .flatten();
    #[cfg(not(feature = "cuda-graph"))]
    let scratch = None;
    let (third, activation) = bias
        .map(|(v, relu)| (Some(v), Some(relu)))
        .unwrap_or_default();
    let product = Product {
        dims,
        layouts: [l, r, dest],
        buffers: Buffers {
            base,
            tensors: bindings,
            third,
            scratch,
        },
        activation,
    };
    if activation.is_some() {
        // Wait for the service's capability decision, not GPU completion.
        // Inside a recorded fit this branch runs only during preparation.
        if !device
            .submit_blocking(move |server| product.launch(server, stream))
            .unwrap_or_else(|e| e.resume())
        {
            return None;
        }
    } else {
        device.submit(move |server| {
            product.launch(server, stream);
        });
    }
    Some(Cuda::import(c))
}

#[cfg(feature = "cube-lt")]
pub(crate) fn try_affine(x: &Matrix, w: &Matrix, bias: &Matrix, relu: bool) -> Option<Matrix> {
    project(x, w, Some((bias, relu)))
}

pub(crate) fn matmul(x: Matrix, y: Matrix) -> Matrix {
    product(&x, &y).unwrap_or_else(|| Cuda::float_matmul(x, y))
}

pub fn try_product(
    left: burn::tensor::Tensor<2>,
    right: burn::tensor::Tensor<2>,
) -> Option<burn::tensor::Tensor<2>> {
    let l = left.try_into_primitive::<Cuda>().ok()?;
    let r = right.try_into_primitive::<Cuda>().ok()?;
    product(&l, &r).map(burn::tensor::Tensor::<2>::from_primitive::<Cuda>)
}

#[cfg(all(test, not(feature = "cpu")))]
mod tests;
