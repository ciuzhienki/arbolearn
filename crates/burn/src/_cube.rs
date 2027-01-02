//! Burn tensors on a CubeCL device may carry a fusion handle or raw storage.
use burn::backend::{Backend, TensorMetadata};
use burn_cubecl::{CubeBackend, CubeDevice, tensor::CubeTensor};
use burn_fusion::{Fusion, FusionBackend, NoOp, get_client, stream::StreamId};
use burn_ir::{InitOperationIr, OperationIr, OperationOutput};

// CUDA dispatch can be eager or fused depending on Cargo feature unification.
pub(crate) trait Import: Backend {
    #[cfg(any(
        feature = "cube-root",
        feature = "cube-loss",
        feature = "cube-linear",
        feature = "cuda-graph",
        feature = "cube-adam"
    ))]
    const EAGER: bool = false;

    // Lazy fusion storage cannot be passed to an eager kernel.
    #[cfg(any(
        feature = "cube-adam",
        feature = "cube-root",
        feature = "cube-loss",
        feature = "cube-linear"
    ))]
    fn eager(_tensor: Self::FloatTensorPrimitive) -> Option<CubeTensor> {
        None
    }

    #[cfg(any(feature = "cube-root", feature = "cube-loss"))]
    fn indices(_tensor: Self::IntTensorPrimitive) -> Option<CubeTensor> {
        None
    }

    #[cfg(feature = "cube-loss")]
    fn mask(_tensor: Self::BoolTensorPrimitive) -> Option<CubeTensor> {
        None
    }

    fn import(tensor: CubeTensor) -> Self::FloatTensorPrimitive;
}

impl Import for CubeBackend {
    #[cfg(any(
        feature = "cube-root",
        feature = "cube-loss",
        feature = "cube-linear",
        feature = "cuda-graph",
        feature = "cube-adam"
    ))]
    const EAGER: bool = true;

    #[cfg(any(
        feature = "cube-adam",
        feature = "cube-root",
        feature = "cube-loss",
        feature = "cube-linear"
    ))]
    fn eager(tensor: CubeTensor) -> Option<CubeTensor> {
        Some(tensor)
    }

    #[cfg(any(feature = "cube-root", feature = "cube-loss"))]
    fn indices(tensor: CubeTensor) -> Option<CubeTensor> {
        Some(tensor)
    }

    #[cfg(feature = "cube-loss")]
    fn mask(tensor: CubeTensor) -> Option<CubeTensor> {
        Some(tensor)
    }

    fn import(tensor: CubeTensor) -> Self::FloatTensorPrimitive {
        tensor
    }
}

impl<B: FusionBackend<FloatTensorPrimitive = CubeTensor>> Import for Fusion<B>
where
    B::FusionRuntime: burn_fusion::FusionRuntime<FusionDevice = CubeDevice>,
{
    fn import(tensor: CubeTensor) -> Self::FloatTensorPrimitive {
        // Register initialized storage just as the fusion backend does for an upload.
        let client = get_client::<B>(&tensor.device);
        let shape = tensor.shape();
        let dtype = tensor.dtype;
        let handle = B::float_tensor_handle(tensor);
        let init = InitOperationIr::create(shape, dtype, || client.register_tensor_handle(handle));
        client
            .register(
                StreamId::current(),
                OperationIr::Init(init),
                NoOp::<B>::new(),
            )
            .output()
    }
}

#[cfg(any(
    feature = "cube-adam",
    feature = "cube-root",
    feature = "cube-loss",
    all(test, feature = "cube-blas", not(feature = "cpu"))
))]
pub(crate) fn raw<const D: usize>(x: &burn::tensor::Tensor<D>) -> Option<CubeTensor> {
    use burn::backend::{Cuda, DType};
    let x = Cuda::eager(x.clone().try_into_primitive::<Cuda>().ok()?)?;
    (matches!(x.device, CubeDevice::Cuda(_))
        && x.dtype == DType::F32
        && x.handle.size() <= u64::from(u32::MAX)
        && !x.meta.is_tiled())
    .then_some(x)
}

// A view may end at the last live element, or contain additional tail
// padding. Only the pitch between successive rows contributes to its
// minimum extent. Check both offsets before subtracting either from size.
#[cfg(any(feature = "cube-blas", feature = "profile-rolling"))]
pub(crate) fn f32_extent(
    rows: usize,
    cols: usize,
    pitch: usize,
    size: u64,
    start: u64,
    end: u64,
) -> Option<usize> {
    let word = size_of::<f32>();
    if cols == 0 || pitch < cols || !start.is_multiple_of(word as u64) {
        return None;
    }
    let visible = size.checked_sub(start)?.checked_sub(end)?;
    let span = rows
        .checked_sub(1)?
        .checked_mul(pitch)?
        .checked_add(cols)?
        .checked_mul(word)?;
    if u64::try_from(span).ok()? > visible {
        return None;
    }
    // A packed copy contains only the logical elements.
    rows.checked_mul(cols)?.checked_mul(word)
}

#[cfg(feature = "cube-blas")]
pub(crate) mod blas;
#[cfg(feature = "cube-dnn")]
pub(crate) mod convolution;
#[cfg(feature = "cube-blas")]
mod vendor;

// CUDA Graph replay bypasses the ordinary kernel input checks. Submit only
// after every staging write succeeded, including a retry with unchanged data.
// CubeCL forwards the stream to the service. A single round trip checks
// the enqueue results and submits dependent work without a device barrier.
#[cfg(feature = "cuda-graph")]
pub(crate) fn after_writes<'a>(
    client: &cubecl::client::Client,
    inputs: impl IntoIterator<Item = &'a cubecl::server::Handle> + Send,
    launch: impl FnOnce() -> Result<(), crate::Error> + Send,
) -> Result<(), crate::Error> {
    client
        .exclusive(move || {
            client
                .check(inputs)
                .map_err(|_| crate::Error::Cuda("staging Burn graph inputs"))?;
            launch()
        })
        .map_err(|_| crate::Error::Cuda("submitting a staged Burn graph"))?
}

// Changing graph inputs must remain private to the recording.
#[cfg(all(feature = "cuda-graph", feature = "cube-loss", feature = "cube-adam"))]
pub(crate) mod refresh;

#[cfg(feature = "cube-root")]
pub(crate) mod root;

// Cargo can unify burn/fusion through a dependency that does not enable
// this package's identically named feature. Query the resolved backend.
#[cfg(any(
    feature = "cube-root",
    feature = "cube-loss",
    feature = "cube-linear",
    feature = "cuda-graph",
    feature = "cube-adam"
))]
/// True when the resolved backend can expose raw eager CUDA tensors.
/// Per-operation layout and dtype checks still apply.
pub fn eager_cuda(device: &crate::Device) -> bool {
    use burn::backend::{Cuda, DispatchDevice};
    Cuda::EAGER
        && matches!(
            device.as_dispatch(),
            DispatchDevice::Cube(CubeDevice::Cuda(_))
        )
}
