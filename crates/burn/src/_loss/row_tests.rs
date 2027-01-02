//! Test the actual accelerated operators, including their graph participation.
//! Checking the high-level loss alone could silently test only a fallback.
use super::*;
use burn::tensor::TensorData;

#[allow(clippy::expect_used)]
fn check(x: Tensor<2>, y: Tensor<2>) {
    assert_eq!(x.dims(), y.dims());
    let (x, y) = (x.into_data(), y.into_data());
    for (a, b) in x
        .as_slice::<f32>()
        .expect("f32 tensor")
        .iter()
        .zip(y.as_slice::<f32>().expect("f32 tensor"))
    {
        assert!((a - b).abs() <= 1.5e-5 * (1. + b.abs()), "{a} != {b}");
    }
}

fn compare(f: impl Fn(bool) -> (Tensor<2>, Tensor<2>)) {
    let (values, gradients) = f(true);
    let (expected, reference) = f(false);
    check(values, expected);
    check(gradients, reference);
}

#[test]
fn selected_errors_share_a_branch_and_respect_both_row_and_model_gradients() {
    let d = crate::default_device().autodiff();
    // Offset into a larger batch, with repeated action slots and both Huber joins.
    for width in [1usize, 3, 33, 137] {
        let values = (0..7 * width)
            .map(|i| (i % width) as f32)
            .collect::<Vec<_>>();
        let slots = [0i32, 0, width as i32 - 1, 0, width as i32 - 1, 0, 0];
        let labels = [8., -1., width as f32, 0.5, 1., 0., 3.];
        let taken = Tensor::<2, Int>::from_data(TensorData::new(slots.to_vec(), [7, 1]), &d)
            .narrow(0, 1, 5);
        let target =
            Tensor::<2>::from_data(TensorData::new(labels.to_vec(), [7, 1]), &d).narrow(0, 1, 5);
        compare(|fast| {
            let raw = Tensor::<2>::from_data(TensorData::new(values.clone(), [7, width]), &d)
                .require_grad();
            let x = raw.clone().narrow(0, 1, 5);
            let rows = if fast {
                rows::evaluate(&x, &target, rows::Kind::Huber(&taken))
                    .expect("eligible selected loss")
            } else {
                huber(target.clone() - x.clone().gather(1, taken.clone()))
            };
            let weights = Tensor::<2>::from_data([[1.], [0.], [0.25], [3.], [0.4]], &d);
            // The second use must contribute to, not overwrite, the branch.
            let cost = (rows.clone() * weights).mean() + x.mean();
            let grads = cost.backward();
            (rows, raw.grad(&grads).expect("gradient"))
        });
    }
}

#[test]
fn policy_view_matches_portable_gradient_for_nonunit_mass_and_padding() {
    let d = crate::default_device().autodiff();
    for width in [2, 31, 32, 33, 65, 151] {
        let values = (0..3 * (width + 2))
            .map(|i| (i % 11) as f32 * 0.5 - 3.)
            .collect::<Vec<_>>();
        let mask = (0..4 * width)
            .map(|i| (i % width) % 3 == 1)
            .collect::<Vec<_>>();
        let labels = (0..4 * width)
            .map(|i| {
                if i / width == 3 || (i % width) % 3 != 0 {
                    0.
                } else if i / width == 1 {
                    1.25f32
                } else {
                    0.125
                }
            })
            .collect::<Vec<_>>();
        let mask =
            Tensor::<2, Bool>::from_data(TensorData::new(mask, [4, width]), &d).narrow(0, 1, 3);
        let target =
            Tensor::<2>::from_data(TensorData::new(labels, [4, width]), &d).narrow(0, 1, 3);
        for blocked in [None, Some(mask)] {
            compare(|fast| {
                let raw =
                    Tensor::<2>::from_data(TensorData::new(values.clone(), [3, width + 2]), &d)
                        .require_grad();
                let x = raw.clone().narrow(1, 1, width);
                let rows = if fast {
                    rows::cross_entropy::<2>(&x, &target, blocked.as_ref())
                        .expect("eligible policy view")
                } else {
                    portable_cross_entropy(x, target.clone(), blocked.clone())
                };
                let weights = Tensor::<2>::from_data([[0.5], [1.25], [4.]], &d);
                let gradients = (rows.clone() * weights).mean().backward();
                (rows, raw.grad(&gradients).expect("gradient"))
            });
        }
    }
}

#[test]
fn a_differentiable_label_keeps_its_gradient() {
    let d = crate::default_device().autodiff();
    let x = Tensor::<2>::from_data([[1., 2.]], &d).require_grad();
    let label = Tensor::<2>::from_data([[0., 1.]], &d).require_grad();
    let current = label.clone() * 0.5;
    assert!(rows::cross_entropy::<2>(&x, &current, None).is_none());
    let loss = cross_entropy(x.clone(), current, None);
    let dl = label.grad(&loss.sum().backward()).expect("gradient");
    check(dl, log_softmax(x.inner(), 1) * -0.5);
}

#[test]
fn single_row_column_offsets_and_strided_labels() {
    let d = crate::default_device().autodiff();
    compare(|fast| {
        let raw = Tensor::<2>::from_data([[91., 0., 0.75, 1.25, 92.]], &d).require_grad();
        let x = raw.clone().narrow(1, 1, 3);
        let y = Tensor::<2>::from_data([[93., 0.25, 0., 0.75, 94.]], &d).narrow(1, 1, 3);
        let mask =
            Tensor::<2, Bool>::from_data([[true, false, true, false, true]], &d).narrow(1, 1, 3);
        let loss = if fast {
            rows::cross_entropy::<2>(&x, &y, Some(&mask)).expect("eligible offset view")
        } else {
            portable_cross_entropy(x, y, Some(mask))
        };
        let grad = raw.grad(&loss.clone().sum().backward()).expect("gradient");
        (loss, grad)
    });
    let x = Tensor::<2>::from_data([[3., 2.], [1., -1.]], &d).require_grad();
    let y = Tensor::<2>::from_data([[99., 1., 0.], [99., 0., 1.]], &d).narrow(1, 1, 2);
    check(
        cross_entropy(x.clone(), y.clone(), None),
        portable_cross_entropy(x, y, None),
    );
}

#[test]
fn an_empty_support_is_invalid_even_on_zero_mass_rows() {
    let d = crate::default_device().autodiff();
    let x = Tensor::<2>::from_data([[1., 9.], [3., 5.]], &d).require_grad();
    let y = Tensor::<2>::from_data([[0., 0.], [0., 1.]], &d);
    let mask = Tensor::<2, Bool>::from_data([[true, true], [true, false]], &d);
    let rows = rows::cross_entropy::<2>(&x, &y, Some(&mask)).expect("eligible mask");
    let ordinary = portable_cross_entropy(x.clone(), y, Some(mask));
    for result in [ordinary, rows.clone()] {
        let values = result.into_data();
        let [bad, valid] = values.as_slice::<f32>().expect("f32 values") else {
            unreachable!()
        };
        assert!(!bad.is_finite() && *valid == 0.);
    }
    check(
        x.grad(&rows.sum().backward()).expect("gradient"),
        Tensor::zeros([2, 2], &d),
    );
}

#[test]
fn masked_rows_and_targets_can_have_different_offsets_and_strides() {
    let d = crate::default_device().autodiff();
    for width in [3usize, 33, 65] {
        let raw = (0..3 * (width + 2))
            .map(|i| (i % 7) as f32 / 3.)
            .collect::<Vec<_>>();
        let labels = (0..3 * (width + 4))
            .map(|i| {
                let (r, c) = (i / (width + 4), i % (width + 4));
                if c == 3 + r { 1.0f32 } else { 0. }
            })
            .collect::<Vec<_>>();
        let blocked = (0..3 * (width + 5))
            .map(|i| {
                let (r, c) = (i / (width + 5), i % (width + 5));
                c != 1 + r && (c + r) % 3 == 0
            })
            .collect::<Vec<_>>();
        let target =
            Tensor::<2>::from_data(TensorData::new(labels, [3, width + 4]), &d).narrow(1, 3, width);
        let mask = Tensor::<2, Bool>::from_data(TensorData::new(blocked, [3, width + 5]), &d)
            .narrow(1, 1, width);
        compare(|fast| {
            let raw = Tensor::<2>::from_data(TensorData::new(raw.clone(), [3, width + 2]), &d)
                .require_grad();
            let x = raw.clone().narrow(1, 1, width);
            let loss = if fast {
                rows::cross_entropy::<2>(&x, &target, Some(&mask)).expect("eligible strided rows")
            } else {
                portable_cross_entropy(x, target.clone(), Some(mask.clone()))
            };
            let grad = raw.grad(&loss.clone().sum().backward()).expect("gradient");
            (loss, grad)
        });
    }
}

#[test]
fn forbidden_label_invalidates_only_its_own_row_and_gives_no_gradient() {
    let d = crate::default_device().autodiff();
    for fast in [false, true] {
        let x =
            Tensor::<2>::from_data([[1., 2., 3.], [9., 8., 7.], [0., 0., 0.]], &d).require_grad();
        let labels = Tensor::<2>::from_data([[0., 1., 0.], [0., 0., 0.], [1., 0., 0.]], &d);
        let mask = Tensor::<2, Bool>::from_data(
            [
                [false, true, false],
                [true, true, true],
                [false, true, false],
            ],
            &d,
        );
        let rows = if fast {
            rows::cross_entropy::<2>(&x, &labels, Some(&mask)).expect("eligible rows")
        } else {
            portable_cross_entropy(x.clone(), labels, Some(mask))
        };
        let read = rows.clone().into_data();
        let [a, b, c] = read.as_slice::<f32>().expect("rows") else {
            unreachable!()
        };
        assert!(
            a.is_nan() && b.is_nan() && (*c - 2f32.ln()).abs() < 1e-6,
            "{read:?}"
        );
        check(
            x.grad(&rows.sum().backward()).expect("grad"),
            Tensor::<2>::from_data([[0., 0., 0.], [0., 0., 0.], [-0.5, 0., 0.5]], &d),
        );
    }
}

#[test]
#[allow(clippy::expect_used)]
fn scalar_mean_handles_strides_nonunit_upstream_and_shared_gradients() {
    let device = crate::default_device().autodiff();
    for [rows, width] in [[1, 1], [1, 19], [11, 1], [2, 3], [257, 1]] {
        for transpose in [false, true] {
            compare(|fast| {
                let data = (0..(width + 2) * rows)
                    .map(|i| (i % 17) as f32 / 5. - 1.)
                    .collect::<Vec<_>>();
                let source =
                    Tensor::<2>::from_data(TensorData::new(data, [rows, width + 2]), &device)
                        .require_grad();
                let view = source.clone().narrow(1, 1, width);
                let view = if transpose { view.transpose() } else { view };
                let value = if fast {
                    mean::apply(&view).expect("eligible view")
                } else {
                    view.mean()
                };
                assert_eq!(value.dims(), [1]);
                let loss = value.clone() * -2.25 + source.clone().square().mean();
                let grad = source
                    .grad(&loss.backward())
                    .expect("gradient of shared input");
                (value.inner().reshape([1, 1]), grad)
            });
        }
    }
    // Tensors outside the autodiff backend retain Burn's native reduction.
    let plain = Tensor::<2>::from_data([[3.], [5.]], &crate::default_device());
    assert!(mean::apply(&plain).is_none());
    check(
        mean(plain.clone()).reshape([1, 1]),
        plain.mean().reshape([1, 1]),
    );
}

#[cfg(feature = "cpu-fast")]
#[test]
#[allow(clippy::expect_used)]
fn flex_scalar_weight_matches_broadcast_bits_on_owned_and_shared_views() {
    use super::mean::Reduction;
    use burn::backend::{Flex, ops::FloatTensorOps};

    let d = crate::Device::flex();
    let make = || {
        Tensor::<2>::from_data([[0.9f32, -0., 0.1], [0., -0.4, 1.]], &d)
            .try_into_primitive::<Flex>()
            .expect("Flex scores")
    };
    let bits = |raw| {
        Tensor::<2>::from_primitive::<Flex>(raw)
            .try_into_vec_as::<f32>()
            .expect("f32 values")
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    let shared = make();
    let before = bits(shared.clone());
    // For a slope of 0.9 and count 3, moving the reciprocal to the
    // other side of the product with -2.3 changes the last bit.
    for (slope, count) in [
        (shared.narrow(0, 1, 1), 1),
        (shared.transpose(0, 1), 3),
        (make(), 6),
    ] {
        let grad = Tensor::<1>::from_data([42., -2.3f32, 77.], &d)
            .narrow(0, 1, 1)
            .try_into_primitive::<Flex>()
            .expect("offset scalar");
        let old = Flex::float_mul(slope.clone(), Flex::scale(grad.clone(), count));
        assert_eq!(bits(Flex::weighted(slope, grad, count)), bits(old));
    }
    assert_eq!(bits(shared), before);
}

#[test]
#[allow(clippy::expect_used)]
fn scalar_row_objectives_reuse_scores_with_nonunit_upstream_derivatives() {
    let d = crate::default_device().autodiff();
    for [n, width] in [[1, 1], [1, 13], [3, 7], [31, 19], [13, 151]] {
        let actions = (0..n).map(|i| i % width).collect::<Vec<_>>();
        let labels = (0..n * width)
            .map(|k| {
                if k % width == (k / width) % width {
                    1.25f32
                } else {
                    0.
                }
            })
            .collect::<Vec<_>>();
        let mask = (0..n * width)
            .map(|k| k % width != (k / width) % width && k % 2 == 1)
            .collect::<Vec<_>>();
        let taken = Tensor::<2, Int>::from_data(TensorData::new(actions, [n, 1]), &d);
        let policy = Tensor::<2>::from_data(TensorData::new(labels, [n, width]), &d);
        let illegal = Tensor::<2, Bool>::from_data(TensorData::new(mask, [n, width]), &d);
        let y = Tensor::<2>::ones([n, 1], &d) * 0.5;
        compare(|fast| {
            let data = (0..n * width)
                .map(|i| (i % 13) as f32 * 0.25 - 1.)
                .collect::<Vec<_>>();
            let x = Tensor::<2>::from_data(TensorData::new(data, [n, width]), &d).require_grad();
            let (value, actor) = if fast {
                (
                    mean_huber(&x, &taken, &y).expect("selected mean"),
                    rows::cross_entropy::<1>(&x, &policy, Some(&illegal)).expect("policy mean"),
                )
            } else {
                (
                    huber(y.clone() - x.clone().gather(1, taken.clone())).mean(),
                    portable_cross_entropy(x.clone(), policy.clone(), Some(illegal.clone())).mean(),
                )
            };
            let total = value * -0.375 + actor * 1.75;
            let gradients = total.clone().backward();
            (
                total.inner().reshape([1, 1]),
                x.grad(&gradients).expect("gradient"),
            )
        });
    }
}

#[test]
#[allow(clippy::expect_used)]
fn a_tracked_target_keeps_its_branch_through_the_mean() {
    let d = crate::default_device().autodiff();
    let x = Tensor::<2>::from_data([[1., 2.], [-2., 0.5]], &d).require_grad();
    let labels = Tensor::<2>::from_data([[0.25, 0.75], [1., 0.]], &d).require_grad();
    let mask = Tensor::<2, Bool>::from_data([[false, false], [false, false]], &d);
    assert!(rows::cross_entropy::<1>(&x, &labels, Some(&mask)).is_none());
    let loss = mean_cross_entropy(x.clone(), labels.clone(), mask);
    let gradient = labels.grad(&loss.backward()).expect("gradient");
    check(gradient, log_softmax(x.inner(), 1) * -0.5);
}

#[test]
#[allow(clippy::expect_used)]
fn squared_objective_preserves_each_coordinate_and_averages_over_all_outputs() {
    let device = crate::default_device().autodiff();
    for [height, width] in [[1, 1], [5, 1], [1, 5], [5, 3], [3, 37]] {
        let make = |padding| {
            let dims = [height, width + padding];
            let values = (0..height * (width + padding))
                .map(|i| ((i + padding) % 17) as f32 / 7. - 0.75)
                .collect::<Vec<_>>();
            Tensor::<2>::from_data(TensorData::new(values, dims), &device)
        };
        let label = make(4).narrow(1, 3, width);
        let weights = make(3).narrow(1, 2, width);
        for reduced in [true, false] {
            compare(|fast| {
                let raw = make(2).require_grad();
                let x = raw.clone().narrow(1, 1, width);
                let (loss, output) = if reduced {
                    let value = if fast {
                        rows::evaluate::<1>(&x, &label, rows::Kind::Squared)
                            .expect("eligible squared mean")
                    } else {
                        (x.clone() - label.clone()).square().mean()
                    };
                    (value.clone() * -1.25, value.reshape([1, 1]))
                } else {
                    let values = if fast {
                        rows::evaluate::<2>(&x, &label, rows::Kind::Squared)
                            .expect("eligible squared coordinates")
                    } else {
                        (x.clone() - label.clone()).square()
                    };
                    assert_eq!(values.dims(), [height, width]);
                    ((values.clone() * weights.clone()).mean(), values)
                };
                let gradients = (loss + x.mean() * 0.25).backward();
                (output, raw.grad(&gradients).expect("shared gradient"))
            });
        }
    }
}

#[test]
#[allow(clippy::expect_used)]
fn squared_objective_delegates_broadcasting_and_trainable_labels_to_burn() {
    let d = crate::default_device().autodiff();
    let x = Tensor::<2>::from_data([[1., -1.], [2., 4.]], &d).require_grad();
    let label = Tensor::<2>::from_data([[0.5, 1.]], &d);
    assert!(rows::evaluate::<1>(&x, &label, rows::Kind::Squared).is_none());
    let target = label.require_grad();
    let full = target.clone().repeat_dim(0, 2);
    assert!(rows::evaluate::<2>(&x, &full, rows::Kind::Squared).is_none());
    for reduced in [true, false] {
        let loss = if reduced {
            mean_squared_error(x.clone(), full.clone())
        } else {
            squared_error(x.clone(), target.clone()).mean()
        };
        let gradients = loss.backward();
        check(
            target.grad(&gradients).expect("trainable label"),
            Tensor::<2>::from_data([[-1., -0.5]], &d),
        );
    }
}
