//! Apply the same head layout to shared, separate and mixed supervision.

use super::{Error, Network, Tensor, forward};
use burn::backend::DType;
use std::ops::Range;

type Pair = (Tensor<2>, Tensor<2>);

/// Validate both heads before any layer can reshape or project the input.
pub(crate) struct Rows {
    policy: Range<usize>,
    value: Range<usize>,
}

impl Rows {
    pub(crate) fn check(
        model: &impl Network,
        input: &Tensor<2>,
        [p, actions]: [usize; 2],
        [v, players]: [usize; 2],
    ) -> Result<Self, Error> {
        let [n, width] = input.dims();
        if width == 0
            || width != model.inputs()
            || actions == 0
            || players == 0
            || actions.checked_add(players) != Some(model.outputs())
            || !(1..=n).contains(&p)
            || !(1..=n).contains(&v)
            || p < n - v
        {
            return Err(Error::Dimensions);
        }
        Ok(Self {
            policy: 0..p,
            value: n - v..n,
        })
    }

    /// Keep full ranges on their original tensor, including joint supervision.
    pub(crate) fn select(self, features: Tensor<2>) -> Pair {
        let [n, width] = features.dims();
        debug_assert_eq!(n, self.value.end);
        let select = |x: Tensor<2>, rows: Range<usize>| {
            if rows.len() == n {
                x
            } else {
                x.slice([rows, 0..width])
            }
        };
        (
            select(features.clone(), self.policy),
            select(features, self.value),
        )
    }
}

pub(crate) fn joined(
    model: &impl Network,
    input: Tensor<2>,
    policy: [usize; 2],
    value: [usize; 2],
) -> Result<Pair, Error> {
    let rows = Rows::check(model, &input, policy, value)?;
    let all = forward(model, input)?;
    Ok(split(all, rows, policy[1]))
}

fn split(all: Tensor<2>, rows: Rows, actions: usize) -> Pair {
    let width = all.dims()[1];
    // One rectangular slice per head also needs only one scatter in reverse.
    (
        all.clone().slice([rows.policy, 0..actions]),
        all.slice([rows.value, actions..width]),
    )
}

/// One categorical and one regression head with unit weights. Dense
/// supervision and policy improvement share this operation.
pub(crate) fn loss(
    model: &impl Network,
    input: Tensor<2>,
    targets: Pair,
    illegal: Option<Tensor<2, burn::tensor::Bool>>,
) -> Result<Tensor<1>, Error> {
    let p = targets.0.dims();
    let v = targets.1.dims();
    #[cfg(feature = "cpu-fast")]
    if p[0] == v[0]
        && p[0] == input.dims()[0]
        && model.value_outputs().is_none()
        && input.device() == crate::Device::flex()
    {
        use crate::_loss::{Labels, mean_columns};
        let rows = Rows::check(model, &input, p, v)?;
        let all = forward(model, input)?;
        let columns = [
            Labels::Categorical(targets.0.clone(), illegal.as_ref()),
            Labels::Regression(targets.1.clone()),
        ];
        if let Some(loss) = mean_columns(&all, columns) {
            return Ok(loss);
        }
        // Keep this forward pass even when a label requires gradients.
        let predictions = split(all, rows, p[1]);
        return Ok(crate::_loss::categorical_regression(
            predictions,
            targets,
            illegal,
            1.,
        ));
    }
    let predictions = predict(model, input, p, v)?;
    Ok(crate::_loss::categorical_regression(
        predictions,
        targets,
        illegal,
        1.,
    ))
}

pub(crate) fn predict(
    model: &impl Network,
    input: Tensor<2>,
    policy: [usize; 2],
    value: [usize; 2],
) -> Result<Pair, Error> {
    let (scores, values) = model.forward_heads(input, policy, value)?;
    // Custom projections must satisfy the same contract as the joined path.
    if scores.dims() != policy
        || values.dims() != value
        || scores.dtype() != DType::F32
        || values.dtype() != DType::F32
    {
        return Err(Error::Output);
    }
    Ok((scores, values))
}

pub(crate) fn actor_critic(model: &impl Network, input: Tensor<2>) -> Result<Pair, Error> {
    let n = input.dims()[0];
    let width = model.outputs().checked_sub(1).ok_or(Error::Dimensions)?;
    predict(model, input, [n, width], [n, 1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{_network::read, default_device};
    use burn::module::{Module, Param};

    #[derive(Module, Debug)]
    struct Fixed {
        scores: Param<Tensor<2>>,
    }

    impl Network for Fixed {
        fn inputs(&self) -> usize {
            1
        }

        fn outputs(&self) -> usize {
            3
        }

        fn forward(&self, input: Tensor<2>) -> Tensor<2> {
            // A malformed request must fail before the network is called.
            assert_eq!(input.dims(), [4, 1]);
            self.scores.val()
        }
    }

    #[test]
    fn rectangular_slices_scatter_gradients_only_to_requested_outputs() -> Result<(), Error> {
        let d = default_device().autodiff();
        let model = Fixed {
            scores: Param::from_tensor(Tensor::from_floats(
                [[1., 2., 3.], [4., 5., 6.], [7., 8., 9.], [10., 11., 12.]],
                &d,
            )),
        };
        let (p, v) = model.forward_heads(Tensor::ones([4, 1], &d), [3, 2], [2, 1])?;
        assert_eq!(read(p.clone())?, [1., 2., 4., 5., 7., 8.]);
        assert_eq!(read(v.clone())?, [9., 12.]);
        let grads = (p.sum() + v.sum().mul_scalar(2.)).backward();
        let slope = model.scores.val().grad(&grads).ok_or(Error::NoGradient)?;
        assert_eq!(
            read(slope)?,
            [1., 1., 0., 1., 1., 0., 1., 1., 2., 0., 0., 2.]
        );
        Ok(())
    }

    #[test]
    fn invalid_requests_fail_before_forward_and_malformed_outputs_before_slicing() {
        let d = default_device();
        for scores in [
            Tensor::zeros([5, 3], &d),
            Tensor::zeros([4, 4], &d),
            Tensor::<2>::zeros([4, 3], &d).cast(DType::F64),
        ] {
            let model = Fixed {
                scores: Param::from_tensor(scores),
            };
            for shape in [[4, 2], [5, 1]] {
                assert!(matches!(
                    model.forward_heads(Tensor::ones(shape, &d), [2, 2], [2, 1]),
                    Err(Error::Dimensions)
                ));
            }
            assert!(matches!(
                model.forward_heads(Tensor::ones([4, 1], &d), [2, 2], [2, 1]),
                Err(Error::Output)
            ));
        }
    }
}
