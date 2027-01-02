//! Wrap freshly validated buffers as ordinary Burn inputs. No label needs gradients.

use crate::_cube::Import;
use arbolearn_device::cuda::CudaTrainingLabels;
use burn::backend::{Cuda, DType};
use burn::tensor::Tensor;
use burn_cubecl::tensor::CubeTensor;

pub(super) fn tensors(labels: CudaTrainingLabels) -> (Tensor<2>, Tensor<2>) {
    let (rows, actions, players) = labels.shape();
    let (client, device, policy, values) = labels.into_parts();
    let tensor = |handle, width| {
        let data = CubeTensor::new_contiguous(
            client.clone(),
            device.clone(),
            [rows, width].into(),
            handle,
            DType::F32,
        );
        Tensor::<2>::from_primitive::<Cuda>(Cuda::import(data)).autodiff()
    };
    (tensor(policy, actions), tensor(values, players))
}
