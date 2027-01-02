//! Two-dimensional projections shared by vector and convolutional models.
use burn::{
    nn::Linear,
    tensor::{Tensor, activation},
};

pub(crate) fn linear(layer: &Linear, input: Tensor<2>, reduce: bool) -> Tensor<2> {
    apply::<false>(layer, input, reduce)
}

pub(super) fn relu(layer: &Linear, input: Tensor<2>, reduce: bool) -> Tensor<2> {
    apply::<true>(layer, input, reduce)
}

fn apply<const RELU: bool>(layer: &Linear, input: Tensor<2>, reduce: bool) -> Tensor<2> {
    let product = if reduce {
        let product = explicit_product(input, layer.weight.val());
        match &layer.bias {
            Some(bias) => product + bias.val().unsqueeze_dim(0),
            None => product,
        }
    } else {
        #[cfg(any(feature = "cpu-fast", feature = "cube-linear"))]
        if let Some(output) = project::apply::<RELU>(layer, &input) {
            return output;
        }
        layer.forward(input)
    };
    if RELU {
        activation::relu(product)
    } else {
        product
    }
}

#[cfg(feature = "cube-linear")]
mod cube;
#[cfg(feature = "cpu-fast")]
mod flex;
#[cfg(any(feature = "cpu-fast", feature = "cube-linear"))]
mod project;
#[cfg(all(feature = "profile-graph", feature = "cube-lt"))]
pub(crate) use project::first;
#[cfg(all(feature = "profile-graph", feature = "cube-lt"))]
pub(super) use project::prefix;

#[cfg(all(
    test,
    feature = "profile-graph",
    feature = "cube-lt",
    not(feature = "cpu")
))]
mod prefix_tests;

// Limit each broadcast to about 32 MiB in float32, or one output column if that alone is larger. Burn can fuse the reduction on supported devices.
fn explicit_product(input: Tensor<2>, weights: Tensor<2>) -> Tensor<2> {
    let [n, hidden] = input.dims();
    let [_, width] = weights.dims();
    let block = ((8 * 1024 * 1024) / n.saturating_mul(hidden).max(1)).max(1);
    let x = input.reshape([n, hidden, 1]);
    let mut parts = Vec::new();
    for start in (0..width).step_by(block) {
        let count = block.min(width - start);
        let w = weights
            .clone()
            .narrow(1, start, count)
            .reshape([1, hidden, count]);
        parts.push((x.clone() * w).sum_dim(1).reshape([n, count]));
    }
    Tensor::cat(parts, 1)
}

// Both eager backends and any provider experiment must preserve the
// comparison direction, including signed zero and inactive NaN gradients.
#[test]
fn activation_and_gradient_masks_match_the_portable_projection() {
    let d = crate::default_device().autodiff();
    let values = [
        [
            -0.,
            0.,
            -1.,
            2.,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            4.,
        ],
        [f32::NAN, -1., 0., -0., 1., 3., 8., -3.],
    ];
    let weights = [
        [1., -2., f32::NAN, 3., 4., -5., 6., 7.],
        [-2., 1., 2., 0., 3., 8., 4., 2.],
    ];
    // Transpose after transferring the operands to exercise both row orders.
    for transpose in [false, true] {
        let orient = |x: Tensor<2>| if transpose { x.transpose() } else { x };
        let x = orient(Tensor::<2>::from_data(values, &d)).require_grad();
        let y = activation::relu(x.clone());
        let grads = (y.clone() * orient(Tensor::<2>::from_data(weights, &d)))
            .sum()
            .backward();
        let out = orient(y).into_data();
        let grad = orient(x.grad(&grads).unwrap()).into_data();
        let pairs = out
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .zip(grad.as_slice::<f32>().unwrap());
        let data = values
            .into_iter()
            .flatten()
            .zip(weights.into_iter().flatten());
        for ((&actual, &slope), (input, weight)) in pairs.zip(data) {
            if input.is_nan() {
                assert!(actual.is_nan());
            } else {
                let expected = if input <= 0. { 0. } else { input };
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
            assert_eq!(slope, if input <= 0. { 0. } else { weight });
        }
    }
}

#[cfg(all(
    test,
    any(
        feature = "cpu-fast",
        all(feature = "cube-linear", not(feature = "cpu"))
    )
))]
mod tests {
    use super::project::apply as fast;
    fn device() -> Option<crate::Device> {
        let d = crate::default_device();
        #[cfg(all(feature = "cube-linear", not(feature = "cpu")))]
        if !crate::_cube::eager_cuda(&d) {
            return None;
        }
        Some(d)
    }
    use super::*;
    use burn::{
        module::{Module, Param},
        tensor::TensorData,
    };

    #[test]
    fn strided_inputs_and_narrowed_bias_use_the_same_forward_as_burn() {
        let Some(d) = device() else {
            return;
        };
        for (rows, inner, width) in [(1, 1, 1), (1, 33, 8), (7, 11, 13), (19, 32, 17)] {
            let vector = |n| {
                (0..n)
                    .map(|i| (i % 23) as f32 * 0.125 - 1.)
                    .collect::<Vec<_>>()
            };
            let matrix = |n, m| Tensor::from_data(TensorData::new(vector(n * m), [n, m]), &d);
            let x = matrix(inner, rows).transpose();
            let w = matrix(width, inner).transpose();
            let b = Tensor::from_data(TensorData::new(vector(width + 2), [width + 2]), &d)
                .narrow(0, 1, width);
            for bias in [None, Some(Param::from_tensor(b))] {
                let layer = Linear {
                    weight: Param::from_tensor(w.clone()),
                    bias,
                };
                let expected = layer.forward(x.clone());
                let y = fast::<false>(&layer, &x).unwrap();
                assert_eq!(expected.clone().into_data(), y.into_data());
                let y = fast::<true>(&layer, &x).unwrap();
                assert_eq!(activation::relu(expected).into_data(), y.into_data());
            }
        }
    }

    #[test]
    fn shared_projection_accumulates_each_tracked_gradient_with_and_without_bias() {
        let Some(d) = device() else {
            return;
        };
        // Train all subsets of the three parents, including a frozen
        // projection in the middle of a trainable network and bias only.
        // Repeat with one row so that a bias derivative is a view.
        let parents = (1..8).map(|m| (m, true)).chain((1..4).map(|m| (m, false)));
        for ((mask, biased), rows) in parents.flat_map(|p| [(p, 1), (p, 3)]) {
            let (track_input, track_weight, track_bias) =
                (mask & 1 != 0, mask & 2 != 0, mask & 4 != 0);
            let run = |specialized: bool| {
                let d = d.clone().autodiff();
                let x = Tensor::<2>::from_data([[1., 2., -1.], [2., -1., -2.]], &d);
                let x = if track_input { x.require_grad() } else { x };
                // Include an exact zero, both signs and views of the operands.
                let w = Tensor::<2>::from_data([[1., 0.], [-2., 1.], [-1., 0.], [0., 1.]], &d)
                    .transpose();
                let b = Tensor::<1>::from_data([0.5, 0., 0., 1., -1., 3.], &d).narrow(0, 1, 4);
                let layer = Linear {
                    weight: Param::from_tensor(w).set_require_grad(track_weight),
                    bias: biased.then(|| Param::from_tensor(b).set_require_grad(track_bias)),
                }
                .train();
                let xt = x.clone().transpose().narrow(0, 0, rows);
                let (a, b) = if specialized {
                    (
                        fast::<true>(&layer, &xt).unwrap(),
                        fast::<false>(&layer, &xt).unwrap(),
                    )
                } else {
                    (
                        activation::relu(layer.forward(xt.clone())),
                        layer.forward(xt),
                    )
                };
                let weights = Tensor::<2>::from_data(
                    [[1., 1., 2., -1.], [0., 1., 3., -2.], [1., -1., 2., 0.]],
                    &d,
                );
                let weights = weights.narrow(0, 0, rows);
                let cost = ((a.clone() * 2. + b.clone()) * weights).sum();
                let grads = cost.backward();
                (
                    a.into_data(),
                    b.into_data(),
                    layer.weight.val().grad(&grads).map(Tensor::into_data),
                    layer
                        .bias
                        .and_then(|b| b.val().grad(&grads))
                        .map(Tensor::into_data),
                    x.grad(&grads).map(Tensor::into_data),
                )
            };
            let actual = run(true);
            assert_eq!(actual.2.is_some(), track_weight);
            assert_eq!(actual.3.is_some(), track_bias);
            assert_eq!(actual.4.is_some(), track_input);
            assert_eq!(actual, run(false));
        }
    }

    #[test]
    fn single_row_bias_accumulates_broadcast_and_distinct_adjoints() {
        let Some(d) = device() else {
            return;
        };
        let layer = Linear {
            weight: Param::from_tensor(Tensor::<2>::ones([2, 4], &d)),
            bias: Some(Param::from_tensor(Tensor::<1>::zeros([4], &d))),
        }
        .train();
        let d = d.autodiff();
        for reverse in [false, true] {
            let a = fast::<false>(&layer, &Tensor::<2>::ones([1, 2], &d)).unwrap();
            let b = fast::<true>(&layer, &Tensor::<2>::ones([1, 2], &d)).unwrap();
            let weighted = (b * Tensor::<2>::from_data([[1., 2., -3., 4.]], &d)).sum();
            let loss = if reverse {
                weighted + a.mean()
            } else {
                a.mean() + weighted
            };
            let grads = loss.backward();
            let db = layer.bias.as_ref().unwrap().val().grad(&grads).unwrap();
            assert_eq!(
                db.try_into_vec_as::<f32>().unwrap(),
                [1.25, 2.25, -2.75, 4.25]
            );
        }
    }

    #[test]
    fn gradients_and_nonfinite_activation_follow_burn() {
        let Some(d) = device() else {
            return;
        };
        // Keep the matrix product exact when Burn uses TF32 and the
        // fast path uses FP32. Only the activation mask should affect dx.
        let layer = Linear {
            weight: Param::from_tensor(Tensor::from_floats(
                [[1., 0.5, 0.125], [-2., 0.25, 0.75]],
                &d,
            )),
            bias: Some(Param::from_tensor(Tensor::zeros([3], &d))),
        };
        let input = Tensor::<2>::from_floats([[1., 2.]], &d);
        let trainable = layer.clone().to_device(&d.clone().autodiff()).train();
        assert!(fast::<false>(&trainable, &input).is_none());
        // A constant input may be in an autodiff context without requiring
        // a gradient. It must still contribute to the trainable weights.
        let constant = input.clone().autodiff();
        assert!(fast::<true>(&trainable, &constant).is_some());
        let loss = linear(&trainable, constant, false).sum();
        let gradients = loss.backward();
        assert!(trainable.weight.val().grad(&gradients).is_some());
        let tracked = input.clone().autodiff().require_grad();
        assert!(fast::<true>(&layer, &tracked).is_none());
        let out = relu(&trainable, tracked.clone(), false);
        let grads = out.sum().backward();
        assert!(tracked.grad(&grads).is_some());
        let bad = Tensor::<2>::from_floats([[f32::NAN, 1.]], &d);
        let y = fast::<true>(&layer, &bad).unwrap().into_data();
        assert!(y.as_slice::<f32>().unwrap().iter().all(|x| x.is_nan()));

        let bad = bad.autodiff().require_grad();
        let y = fast::<true>(&trainable, &bad).unwrap();
        assert!(
            y.clone()
                .into_data()
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.is_nan())
        );
        let grad = y.sum().backward();
        let reference = activation::relu(trainable.forward(bad.clone()))
            .sum()
            .backward();
        let dx = bad.grad(&grad).unwrap().into_data();
        assert_eq!(dx, bad.grad(&reference).unwrap().into_data());
        // Burn masks outputs <= 0, so NaN keeps the upstream gradient.
        assert_eq!(dx.as_slice::<f32>().unwrap(), [1.625, -1.]);
    }
}
