//! Check the cuDNN entry points before creating any resource whose destructor needs them.
use cudarc::cudnn::sys;
use std::{ffi::c_void, sync::OnceLock};

const REQUIRED: [&str; 23] = [
    "cudnnCreate",
    "cudnnDestroy",
    "cudnnSetStream",
    "cudnnCreateTensorDescriptor",
    "cudnnDestroyTensorDescriptor",
    "cudnnSetTensor4dDescriptor",
    "cudnnCreateFilterDescriptor",
    "cudnnDestroyFilterDescriptor",
    "cudnnSetFilter4dDescriptor",
    "cudnnCreateConvolutionDescriptor",
    "cudnnDestroyConvolutionDescriptor",
    "cudnnSetConvolution2dDescriptor",
    "cudnnSetConvolutionGroupCount",
    "cudnnSetConvolutionMathType",
    "cudnnGetConvolutionForwardAlgorithm_v7",
    "cudnnGetConvolutionBackwardDataAlgorithm_v7",
    "cudnnGetConvolutionBackwardFilterAlgorithm_v7",
    "cudnnGetConvolutionForwardWorkspaceSize",
    "cudnnGetConvolutionBackwardDataWorkspaceSize",
    "cudnnGetConvolutionBackwardFilterWorkspaceSize",
    "cudnnConvolutionForward",
    "cudnnConvolutionBackwardData",
    "cudnnConvolutionBackwardFilter",
];

fn complete(found: impl FnMut(&str) -> bool) -> bool {
    REQUIRED.into_iter().all(found)
}

pub(crate) fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // SAFETY: Use the trusted `cudarc` library search outside capture.
        if !unsafe { sys::is_culib_present() } {
            return false;
        }
        // SAFETY: `cudarc` retains the selected library for the life of the process.
        let library = unsafe { sys::culib() };
        complete(|name| {
            // SAFETY: Only check the address. All calls use the typed `cudarc` bindings.
            unsafe { library.get::<*const c_void>(name.as_bytes()) }
                .is_ok_and(|address| !(*address).is_null())
        })
    })
}

#[test]
fn every_required_symbol_must_be_present() {
    assert!(complete(|_| true));
    for missing in REQUIRED {
        assert!(!complete(|name| name != missing), "{missing}");
    }
}
