//! Vendor bias and ReLU epilogues on the CubeCL service stream.
//! Layout descriptors are host-only. No stream or device pointer is cached.
use super::{CUstream, Layout, ServerError, error};
use cudarc::cublaslt::{
    result::{self, CublasError},
    sys::{
        cublasComputeType_t::CUBLAS_COMPUTE_32F_PEDANTIC,
        cublasLtEpilogue_t::{CUBLASLT_EPILOGUE_BIAS, CUBLASLT_EPILOGUE_RELU_BIAS},
        cublasLtHandle_t,
        cublasLtMatmulDescAttributes_t::{
            CUBLASLT_MATMUL_DESC_BIAS_POINTER, CUBLASLT_MATMUL_DESC_EPILOGUE,
        },
        cublasLtMatmulPreferenceAttributes_t::{
            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
        },
        cublasStatus_t::{CUBLAS_STATUS_ARCH_MISMATCH, CUBLAS_STATUS_NOT_SUPPORTED},
        cudaDataType::CUDA_R_32F,
    },
};
use std::{ffi::c_void, mem::size_of_val, ptr};

type Result<T> = std::result::Result<T, CublasError>;

// Only constructed here with freshly created opaque objects and their
// corresponding destructors. All lifetimes stay on the service thread.
struct Owned<T: Copy>(T, unsafe fn(T) -> Result<()>);

impl<T: Copy> Drop for Owned<T> {
    fn drop(&mut self) {
        // SAFETY: unique ownership, including on early returns.
        let _ = unsafe { (self.1)(self.0) };
    }
}

pub(super) struct Handle(Owned<cublasLtHandle_t>);

impl Handle {
    pub(super) fn new() -> Option<Self> {
        // SAFETY: probe the trusted CUDA library search path before
        // cudarc tries to resolve symbols from the optional library.
        if !unsafe { cudarc::cublaslt::sys::is_culib_present() } {
            return None;
        }
        result::create_handle()
            .ok()
            .map(|h| Self(Owned(h, result::destroy_handle)))
    }
}

fn alignment(p: *const c_void) -> u32 {
    // The heuristic assumes 256 bytes by default. Views may start later.
    1u32 << (p as usize).trailing_zeros().min(8)
}

pub(super) struct Affine {
    pub dims: [i32; 3],
    pub layouts: [Layout; 3],
    pub input: *const c_void,
    pub weight: *const c_void,
    pub bias: *const c_void,
    pub out: *mut c_void,
    pub relu: bool,
}

impl Affine {
    /// False is a preflight miss. After any launch attempt the caller
    /// must propagate failure through the destination, never retry it.
    ///
    /// # Safety
    ///
    /// Inputs must be resolved F32 resources with validated layouts and
    /// live until the stream has consumed them. The destination must be fresh.
    pub(super) unsafe fn launch(
        self,
        handle: &Handle,
        stream: CUstream,
    ) -> std::result::Result<bool, ServerError> {
        // SAFETY: the caller supplies all four resources in this context.
        unsafe { self.invoke(handle.0.0, stream) }.map_err(|_| error("cuBLASLt dense projection"))
    }

    unsafe fn invoke(self, handle: cublasLtHandle_t, stream: CUstream) -> Result<bool> {
        let prepare = || -> Result<_> {
            let [m, k, n] = self.dims;
            let [x, w, y] = self.layouts;
            let layout = |r: i32, c: i32, stride: Layout| -> Result<_> {
                Ok(Owned(
                    result::create_matrix_layout(
                        CUDA_R_32F,
                        r as u64,
                        c as u64,
                        stride.pitch.into(),
                    )?,
                    result::destroy_matrix_layout,
                ))
            };
            // Column-major Y^T = W^T X^T. The epilogue broadcasts a vector
            // of n elements over the m columns, before applying ReLU.
            let a = layout(n, k, w)?;
            let b = layout(k, m, x)?;
            let c = layout(n, m, y)?;
            let desc = Owned(
                result::create_matmul_desc(CUBLAS_COMPUTE_32F_PEDANTIC, CUDA_R_32F)?,
                result::destroy_matmul_desc,
            );
            let pref = Owned(result::create_matmul_pref()?, result::destroy_matmul_pref);
            let kind = if self.relu {
                CUBLASLT_EPILOGUE_RELU_BIAS
            } else {
                CUBLASLT_EPILOGUE_BIAS
            };
            // SAFETY: the attribute types and lengths match the corresponding
            // enum, device pointer and u32 alignment fields. Descriptors live
            // until the last library call, including on heuristic failure.
            let algorithm = unsafe {
                result::set_matmul_desc_attribute(
                    desc.0,
                    CUBLASLT_MATMUL_DESC_EPILOGUE,
                    ptr::from_ref(&kind).cast(),
                    size_of_val(&kind),
                )?;
                result::set_matmul_desc_attribute(
                    desc.0,
                    CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    ptr::from_ref(&self.bias).cast(),
                    size_of_val(&self.bias),
                )?;
                for (key, address) in [
                    (CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, self.weight),
                    (CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, self.input),
                    (
                        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                        self.out.cast_const(),
                    ),
                    (
                        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
                        self.out.cast_const(),
                    ),
                ] {
                    let bytes = alignment(address);
                    if bytes < 256 {
                        result::set_matmul_pref_attribute(
                            pref.0,
                            key,
                            ptr::from_ref(&bytes).cast(),
                            size_of_val(&bytes),
                        )?;
                    }
                }
                result::get_matmul_algo_heuristic(handle, desc.0, a.0, b.0, c.0, c.0, pref.0)
            }?;
            Ok((a, b, c, desc, algorithm))
        };
        let (a, b, c, desc, plan) = match prepare() {
            Ok(parts) if parts.4.workspaceSize == 0 => parts,
            Ok(_) | Err(CublasError(CUBLAS_STATUS_NOT_SUPPORTED | CUBLAS_STATUS_ARCH_MISMATCH)) => {
                return Ok(false);
            }
            Err(e) => return Err(e),
        };
        let (alpha, beta) = (1.0f32, 0.0f32);
        // SAFETY: layouts and pointers above describe the same live
        // resources as the heuristic. beta=0 ignores prior output data.
        unsafe {
            result::matmul(
                handle,
                desc.0,
                ptr::from_ref(&alpha).cast(),
                ptr::from_ref(&beta).cast(),
                self.weight,
                a.0,
                self.input,
                b.0,
                self.out.cast_const(),
                c.0,
                self.out,
                c.0,
                &plan.algo,
                ptr::null_mut(),
                0,
                stream.cast(),
            )?;
        }
        Ok(true)
    }
}

#[test]
fn alignment_respects_the_actual_view_offset() {
    for (offset, expected) in [(0, 256), (4, 4), (12, 4), (48, 16), (64, 64), (512, 256)] {
        let addr = ptr::without_provenance(4096 + offset);
        assert_eq!(alignment(addr), expected);
    }
}
