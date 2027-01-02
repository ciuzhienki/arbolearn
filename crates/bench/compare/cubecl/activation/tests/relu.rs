//! Exercise the public activation entry points on real CubeCL storage tiles.
//! The reference uses host row order and never calls the candidate kernel.

use burn_backend::{
    DType, TensorData,
    cubecl::dtype_to_storage_type,
    ops::{ActivationOps, FloatTensorOps},
};
use burn_cubecl::{CubeBackend, CubeDevice, ops::into_data_sync, tensor::CubeTensor};
use cubek::matmul::tiled::storage::{Axis, StorageLevels, tile};

const HEIGHT: usize = 64;
const WIDTH: usize = 96;
const SHAPE: [usize; 2] = [HEIGHT, WIDTH];
const BLOCK: (usize, usize) = (16, 32);

fn device() -> CubeDevice {
    CubeDevice::cuda(0).expect("CUDA device 0 must be visible")
}

fn rows(device: &CubeDevice, values: Vec<f32>, shape: [usize; 2]) -> CubeTensor {
    CubeBackend::float_from_data(TensorData::new(values, shape.to_vec()), device)
}

fn tiled(x: CubeTensor, (h, w): (usize, usize)) -> CubeTensor {
    const ROW: Axis = Axis(0);
    const COL: Axis = Axis(1);
    let dtype = x.dtype;
    let device = x.device.clone();
    let client = x.client.clone();
    let layout = StorageLevels::new(&[(COL, w), (ROW, h)]).grid(&[COL, ROW]);
    let out = tile(
        &client,
        x.binding(),
        &[ROW, COL],
        dtype_to_storage_type(dtype),
        None,
        layout,
    )
    .expect("tile dimensions divide the matrix");
    let result = CubeTensor::new(client, out.handle, *out.metadata, device, dtype);
    assert!(result.meta.is_tiled());
    assert_ne!(result.meta.shape().as_slice(), SHAPE.as_slice());
    result
}

fn values(t: CubeTensor, shape: [usize; 2]) -> Vec<f32> {
    assert!(!t.meta.is_tiled());
    assert_eq!(t.meta.shape().as_slice(), shape.as_slice());
    assert_eq!(t.dtype, DType::F32);
    into_data_sync(t).as_slice::<f32>().unwrap().to_vec()
}

fn input(i: usize) -> f32 {
    ((i / WIDTH * 19 + i % WIDTH * 5) % 17) as f32 - 8.
}

#[test]
fn tiled_forward() {
    let x = (0..HEIGHT * WIDTH).map(input).collect();
    let y = CubeBackend::relu(tiled(rows(&device(), x, SHAPE), BLOCK));
    for (i, v) in values(y, SHAPE).into_iter().enumerate() {
        assert_eq!(v, input(i).max(0.), "forward at element {i}");
    }
}

fn backward(y_tile: Option<(usize, usize)>, g_tile: Option<(usize, usize)>, n: usize) {
    let device = device();
    let ys = (0..HEIGHT * WIDTH).map(|i| input(i).max(0.)).collect();
    let grads: Vec<_> = (0..n * WIDTH).map(|i| (i % 257) as f32 - 128.).collect();
    let mut y = rows(&device, ys, SHAPE);
    let mut g = rows(&device, grads.clone(), [n, WIDTH]);
    if let Some(block) = y_tile {
        y = tiled(y, block);
    }
    if let Some(block) = g_tile {
        g = tiled(g, block);
    }
    let dx = CubeBackend::relu_backward(y, g);
    for (i, v) in values(dx, SHAPE).into_iter().enumerate() {
        let expected = if input(i) <= 0. {
            0.
        } else {
            grads[i % grads.len()]
        };
        assert_eq!(v, expected, "gradient at element {i}");
    }
}

#[test]
fn tiled_output_plain_gradient() {
    backward(Some(BLOCK), None, HEIGHT);
}

#[test]
fn plain_output_tiled_gradient() {
    backward(None, Some(BLOCK), HEIGHT);
}

#[test]
fn different_tiles_same_logical_shape() {
    backward(Some(BLOCK), Some((32, 16)), HEIGHT);
}

#[test]
fn broadcast_gradient() {
    backward(None, None, 1);
    backward(Some(BLOCK), None, 1);
}

#[test]
fn tiled_mixed_precision_keeps_gradient_dtype() {
    let device = device();
    let ys = (0..HEIGHT * WIDTH).map(|i| input(i).max(0.)).collect();
    let y = tiled(rows(&device, ys, SHAPE), BLOCK);
    let active = 1. + f64::EPSILON;
    let data = TensorData::new(vec![active; HEIGHT * WIDTH], SHAPE.to_vec());
    let g = tiled(CubeBackend::float_from_data(data, &device), BLOCK);
    let dx = CubeBackend::relu_backward(y, g);
    assert!(!dx.meta.is_tiled());
    assert_eq!(dx.meta.shape().as_slice(), SHAPE.as_slice());
    assert_eq!(dx.dtype, DType::F64);
    let result = into_data_sync(dx);
    let values = result.as_slice::<f64>().unwrap();
    assert_eq!(values.len(), HEIGHT * WIDTH);
    for (i, &v) in values.iter().enumerate() {
        let expected = if input(i) <= 0. { 0. } else { active };
        assert_eq!(v, expected, "mixed precision at element {i}");
    }
}

#[test]
fn signed_zeros_nan_and_nonfinite_gradients() {
    let device = device();
    let inf = f32::INFINITY;
    let nan = f32::NAN;
    let shape = [1, 8];
    let row = |data: [f32; 8]| rows(&device, data.to_vec(), shape);
    let y = CubeBackend::relu(row([-0., 0., -1., -inf, 2., inf, nan, 4.]));
    let output = values(y.clone(), shape);
    assert!(output[..4].iter().all(|v| v.to_bits() == 0));
    assert_eq!(&output[4..6], &[2., inf]);
    assert!(output[6].is_nan());
    assert_eq!(output[7], 4.);
    let grad = row([nan, inf, -inf, 1., -0., inf, 3., nan]);
    let dx = values(CubeBackend::relu_backward(y, grad), shape);
    assert!(dx[..4].iter().all(|v| v.to_bits() == 0));
    assert_eq!(dx[4].to_bits(), (-0f32).to_bits());
    assert_eq!(&dx[5..7], &[inf, 3.]);
    assert!(dx[7].is_nan());
}
