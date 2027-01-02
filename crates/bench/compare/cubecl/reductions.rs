//! Reverse rules for reductions. Check gradients both as leaf views
//! and as inputs to repeated and layout-changing operations.
use burn::tensor::{Tensor, TensorData};

fn compare<const D: usize>(shape: [usize; D], axis: Option<usize>, mean: bool, swapped: bool) {
    let device = arbolearn_burn::default_device().autodiff();
    let n = shape.iter().product::<usize>();
    let input = (0..n).map(|i| (i % 13) as f32 - 6.).collect::<Vec<_>>();
    let inputs = || {
        let x =
            Tensor::<D>::from_data(TensorData::new(input.clone(), shape), &device).require_grad();
        let source = if swapped {
            x.clone().swap_dims(0, D - 1)
        } else {
            x.clone()
        };
        (x, source)
    };
    let (x, source) = inputs();
    let dims = source.dims();
    let extent = axis.map_or(n, |i| dims[i]);
    let scale = if mean { 1. / extent as f32 } else { 1. };
    let upstream = |index: usize| (index % 7) as f32 - 3.;
    let f = |operand: Tensor<D>| {
        if let Some(axis) = axis {
            let y = if mean {
                operand.mean_dim(axis)
            } else {
                operand.sum_dim(axis)
            };
            let weights = (0..n / extent).map(upstream).collect::<Vec<_>>();
            let z = Tensor::from_data(TensorData::new(weights, y.dims()), &device);
            (y * z).sum()
        } else {
            (if mean { operand.mean() } else { operand.sum() }) * upstream(0)
        }
    };
    let mut expected = Vec::new();
    for i in 0..n {
        let mut coord = [0; D];
        let mut j = i;
        for axis in (0..D).rev() {
            coord[axis] = j % shape[axis];
            j /= shape[axis];
        }
        if swapped {
            coord.swap(0, D - 1);
        }
        let outer = if let Some(axis) = axis {
            (0..D)
                .filter(|&i| i != axis)
                .fold(0, |v, i| v * dims[i] + coord[i])
        } else {
            0
        };
        expected.push(scale * upstream(outer));
    }
    let g = f(source.clone()).backward();
    let a = x.grad(&g).unwrap();
    assert_eq!(a.dims(), shape);
    assert_eq!(a.into_data().try_into_vec::<f32>().unwrap(), expected);
    // Read a broadcast derivative more than once and accumulate through
    // two parents, one with a nonuniform local derivative.
    let (x, source) = inputs();
    let g = (f(source.clone()) + f(source.square())).backward();
    let merged = x
        .grad(&g)
        .unwrap()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    for ((x, g), actual) in input.iter().zip(expected).zip(merged) {
        assert!(
            (actual - (g + 2. * x * g)).abs() <= 2e-6,
            "{shape:?} {axis:?} {actual}"
        );
    }
}

#[test]
fn reductions_preserve_both_gradient_shape_and_values() {
    for mean in [false, true] {
        for axis in [None, Some(0)] {
            compare([7], axis, mean, false);
        }
        for swap in [false, true] {
            for axis in [None, Some(0), Some(1), Some(2)] {
                compare([5, 1, 7], axis, mean, swap);
                compare([2, 4, 3], axis, mean, swap);
            }
        }
    }
}
