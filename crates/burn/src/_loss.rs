//! Elementwise objectives for first-order Burn learners.
use burn::tensor::{Bool, Int, Tensor, activation::log_softmax};

#[cfg(feature = "cpu-fast")]
mod columns;
#[cfg(feature = "cpu-fast")]
pub(crate) use columns::{Labels, mean_columns};
#[cfg(feature = "cube-loss")]
mod cube;
#[cfg(feature = "cpu-fast")]
mod flex;
#[cfg(feature = "cpu-fast")]
mod host;
#[cfg(any(feature = "cpu-fast", feature = "cube-loss"))]
mod mean;
#[cfg(all(
    test,
    any(
        feature = "cpu-fast",
        all(feature = "cube-loss", not(feature = "cpu"), not(feature = "fusion"))
    )
))]
mod row_tests;
#[cfg(any(feature = "cpu-fast", feature = "cube-loss"))]
mod rows;

/// One class distribution and one real vector per example. Classification
/// averages over rows, regression over all coordinates. A unit weight
/// avoids scaling the value loss on dense and policy training paths.
pub(crate) fn categorical_regression(
    predictions: (Tensor<2>, Tensor<2>),
    targets: (Tensor<2>, Tensor<2>),
    illegal: Option<Tensor<2, Bool>>,
    weight: f32,
) -> Tensor<1> {
    let categorical = mean_cross_entropy(predictions.0, targets.0, illegal);
    let real = mean_squared_error(predictions.1, targets.1);
    categorical + if weight == 1. { real } else { real * weight }
}

/// Average an objective over every row and output. The fast path keeps
/// the incoming derivative scalar until it reaches the original tensor.
pub(crate) fn mean(values: Tensor<2>) -> Tensor<1> {
    #[cfg(any(feature = "cpu-fast", feature = "cube-loss"))]
    if let Some(result) = mean::apply(&values) {
        return result;
    }
    values.mean()
}

/// Squared errors for a label that can be a strided view of a larger
/// prediction target. Keep each coordinate for masked or weighted updates.
pub(crate) fn squared_error(scores: Tensor<2>, labels: Tensor<2>) -> Tensor<2> {
    #[cfg(any(feature = "cpu-fast", feature = "cube-loss"))]
    if let Some(values) = rows::evaluate(&scores, &labels, rows::Kind::Squared) {
        return values;
    }
    (scores - labels).square()
}

/// Use the same element order and denominator for regression, value
/// learning, and policy distillation. A tracked label needs both derivatives.
pub(crate) fn mean_squared_error(scores: Tensor<2>, labels: Tensor<2>) -> Tensor<1> {
    #[cfg(any(feature = "cpu-fast", feature = "cube-loss"))]
    if let Some(value) = rows::evaluate(&scores, &labels, rows::Kind::Squared) {
        return value;
    }
    mean((scores - labels).square())
}

/// Reduce each categorical head to one scalar per row. Check the raw
/// head before masking, as in residual training. An invalid value in an
/// unselected slot must not turn into a plausible likelihood or loss.
/// Propagate failure on device through the ordinary loss read.
fn categorical(
    logits: Tensor<2>,
    illegal: Option<Tensor<2, Bool>>,
    zero_mass: Option<&Tensor<2, Bool>>,
    reduce: impl FnOnce(Tensor<2>) -> Tensor<2>,
) -> Tensor<2> {
    let bad = logits.clone().is_finite().bool_not().any_dim(1);
    let (logits, bad) = match illegal {
        // A padding label can have zero mass, but the distribution still
        // needs at least one legal slot for its normalizer.
        Some(mask) => {
            let mut bad = bad.bool_or(mask.clone().all_dim(1));
            if let Some(zero) = zero_mass {
                let forbidden = mask.clone().bool_and(zero.clone().bool_not());
                bad = bad.bool_or(forbidden.any_dim(1));
            }
            (logits.mask_fill(mask, f32::NEG_INFINITY), bad)
        }
        None => (logits, bad),
    };
    // A row of -inf would poison the softmax derivative even with zero
    // upstream weight. Normalize only finite, supported rows as supplied.
    let safe = logits.mask_fill(bad.clone(), 0.);
    reduce(log_softmax(safe, 1)).mask_fill(bad, f32::NAN)
}

pub(crate) fn selected_log_probability(
    logits: Tensor<2>,
    illegal: Tensor<2, Bool>,
    slots: Tensor<2, Int>,
) -> Tensor<2> {
    categorical(logits, Some(illegal), None, |log_p| log_p.gather(1, slots))
}

pub(crate) fn cross_entropy(
    logits: Tensor<2>,
    target: Tensor<2>,
    illegal: Option<Tensor<2, Bool>>,
) -> Tensor<2> {
    #[cfg(any(feature = "cpu-fast", feature = "cube-loss"))]
    if let Some(loss) = rows::cross_entropy(&logits, &target, illegal.as_ref()) {
        return loss;
    }
    portable_cross_entropy(logits, target, illegal)
}

pub(crate) fn mean_cross_entropy(
    logits: Tensor<2>,
    target: Tensor<2>,
    illegal: impl Into<Option<Tensor<2, Bool>>>,
) -> Tensor<1> {
    let illegal = illegal.into();
    #[cfg(any(feature = "cpu-fast", feature = "cube-loss"))]
    if let Some(cost) = rows::cross_entropy(&logits, &target, illegal.as_ref()) {
        return cost;
    }
    mean(portable_cross_entropy(logits, target, illegal))
}

fn portable_cross_entropy(
    logits: Tensor<2>,
    target: Tensor<2>,
    illegal: Option<Tensor<2, Bool>>,
) -> Tensor<2> {
    let zero = target.clone().equal_scalar(0.);
    categorical(logits, illegal, Some(&zero), |log_p| {
        // An unvisited legal action still belongs in the normalizer.
        // Its log probability can be -inf even for finite scores when
        // subtracting opposite extremes. Zero mass contributes exactly zero.
        // A trainable label still has derivative -log(p) at zero
        // wherever that log probability is finite.
        let skip = if target.is_tracked() {
            zero.clone().bool_and(log_p.clone().is_finite().bool_not())
        } else {
            zero.clone()
        };
        let log_p = log_p.mask_fill(skip, 0.);
        (target * log_p).sum_dim(1).neg()
    })
}

#[cfg(feature = "cpu-fast")]
pub(crate) use host::policy_row;
#[cfg(all(feature = "cpu-fast", feature = "mlp-plan"))]
pub(crate) use host::{squared_residual, unit_huber};
#[cfg(any(feature = "cpu-fast", feature = "cube-loss"))]
pub(crate) use rows::mean_huber;

/// Unit-threshold Huber value and its first derivative for each residual.
///
/// H(r) = max over |s| <= 1 of s * (r - s/2). At the maximizer
/// s = clamp(r, -1, 1), the derivative with respect to r is exactly s,
/// including at the join. Holding s fixed for backpropagation removes
/// two masked branches and avoids squaring large residuals. This identity
/// is for first derivatives only. Weighting and reduction stay with callers.
pub(crate) fn huber<const D: usize>(residuals: Tensor<D>) -> Tensor<D> {
    let slope = residuals.clone().detach().clamp(-1., 1.);
    (residuals - slope.clone() * 0.5) * slope
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{nn::loss::HuberLossConfig, tensor::TensorData};

    #[test]
    fn sparse_targets_keep_legal_alternatives_and_ignore_overflowing_zero_terms() {
        let d = crate::default_device().autodiff();
        for masked in [false, true] {
            let logits = Tensor::<2>::from_data(
                [[f32::MAX, -f32::MAX, -f32::MAX], [0., 0., 0.], [0., 0., 0.]],
                &d,
            )
            .require_grad();
            let illegal =
                masked.then(|| Tensor::<2, Bool>::from_data([[false, false, true]; 3], &d));
            // A padded row has no mass and must have zero derivative.
            let target = Tensor::<2>::from_data([[1.0f32, 0., 0.], [1., 0., 0.], [0., 0., 0.]], &d);
            let loss = cross_entropy(logits.clone(), target, illegal);
            let count = if masked { 2.0f32 } else { 3. };
            let check = |t: Tensor<2>, expected: &[f32]| {
                let values = t.into_data();
                let values = values.as_slice::<f32>().unwrap();
                assert_eq!(values.len(), expected.len());
                for (&actual, &expected) in values.iter().zip(expected) {
                    assert!((actual - expected).abs() < 2e-6, "{actual} != {expected}");
                }
            };
            check(loss.clone(), &[0., count.ln(), 0.]);
            let p = 1. / count;
            check(
                logits.grad(&loss.sum().backward()).unwrap(),
                &[
                    0.,
                    0.,
                    0.,
                    p - 1.,
                    p,
                    if masked { 0. } else { p },
                    0.,
                    0.,
                    0.,
                ],
            );
        }
    }

    #[test]
    fn invalid_logits_cannot_be_hidden_by_selection_or_masking() {
        let d = crate::default_device().autodiff();
        for bad in [f32::NEG_INFINITY, f32::NAN, f32::INFINITY] {
            let logits = Tensor::<2>::from_data([[0.0f32, bad], [bad, 0.], [0., 0.]], &d);
            let illegal =
                Tensor::<2, Bool>::from_data([[false, false], [true, false], [false, false]], &d);
            let slots = Tensor::<2, Int>::from_data([[0i32], [1], [0]], &d);
            let target = Tensor::<2>::from_data([[1.0f32, 0.], [0., 1.], [0., 1.]], &d);
            for result in [
                selected_log_probability(logits.clone(), illegal.clone(), slots),
                cross_entropy(logits, target, Some(illegal)),
            ] {
                let values = result.into_data();
                let [a, b, c] = values.as_slice::<f32>().unwrap() else {
                    panic!("one result per row")
                };
                assert!(!a.is_finite() && !b.is_finite() && c.is_finite());
            }
        }
    }

    #[test]
    fn matches_burn_values_and_weighted_gradients_at_both_joins() {
        let d = crate::default_device().autodiff();
        let errors = [
            -450.,
            -1.0f32.next_up(),
            -1.,
            -1.0f32.next_down(),
            -0.375,
            -0.,
            0.,
            0.125,
            1.0f32.next_down(),
            1.,
            1.0f32.next_up(),
            5.,
            1e14,
        ];
        let eval = |stock| {
            let x = Tensor::<1>::from_data(TensorData::from(errors), &d).require_grad();
            let w = Tensor::<1>::from_data(
                TensorData::from([1.25f32, 1., 7., 1., 0., 0.75, 1., 0.5, 0.5, 3., 1., 4., 0.5]),
                &d,
            );
            let values = if stock {
                HuberLossConfig::new(1.).init().forward_residuals(x.clone())
            } else {
                huber(x.clone())
            };
            let gradients = (w * values.clone()).mean().backward();
            (values.into_data(), x.grad(&gradients).unwrap().into_data())
        };
        let (values, gradients) = eval(false);
        let (expected, derivative) = eval(true);
        for (x, y) in [(&values, &expected), (&gradients, &derivative)] {
            for (&a, &b) in x
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .zip(y.as_slice::<f32>().unwrap())
            {
                assert!((a - b).abs() <= f32::EPSILON * (1. + b.abs()), "{a} != {b}");
            }
        }
    }

    #[test]
    fn tails_stay_linear_and_nonfinite_errors_remain_detectable() {
        let d = crate::default_device().autodiff();
        let x = Tensor::<2>::from_data(
            [[
                f32::MAX,
                -f32::MAX,
                f32::NAN,
                f32::NEG_INFINITY,
                f32::INFINITY,
            ]],
            &d,
        )
        .require_grad();
        let values = huber(x.clone());
        let y = values.to_data();
        let y = y.as_slice::<f32>().unwrap();
        assert_eq!(&y[..2], &[f32::MAX, f32::MAX]);
        assert!(y[2..].iter().all(|v| !v.is_finite()));
        let grad = x.grad(&values.sum().backward()).unwrap().into_data();
        assert_eq!(&grad.as_slice::<f32>().unwrap()[..2], &[1., -1.]);
    }
}
