//! Pack the reverse pass for a dense sequence of independently averaged
//! objectives. The forward path still uses each original row loss and
//! reduction. Avoid a full zero matrix and reverse scatter per column block.

use super::{flex, mean::Reduction};
use burn::{
    backend::{Flex, ops::FloatTensorOps, tensor::FloatTensor},
    tensor::{Bool, Tensor},
};
use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind, unary},
};

#[derive(Debug)]
struct Columns;

impl Backward<Flex, 1> for Columns {
    type State = Vec<(FloatTensor<Flex>, usize)>;

    fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        unary::<Flex, _>(ops.parents, ops.node, grads, |grad| {
            let parts = ops
                .state
                .into_iter()
                .map(|(slope, count)| Flex::weighted(slope, grad.clone(), count))
                .collect();
            Flex::float_cat(parts, 1)
        });
    }
}

pub(crate) enum Labels<'a> {
    Categorical(Tensor<2>, Option<&'a Tensor<2, Bool>>),
    Regression(Tensor<2>),
}

/// Each label block supervises all rows of the corresponding columns.
/// A trainable label needs the ordinary two-input derivative.
pub(crate) fn mean_columns<'a>(
    scores: &Tensor<2>,
    columns: impl IntoIterator<Item = Labels<'a>>,
) -> Option<Tensor<1>> {
    if !scores.is_autodiff() || scores.device() != crate::Device::flex() {
        return None;
    }
    let [rows, width] = scores.dims();
    let parent = scores.clone().try_into_primitive::<Autodiff<Flex>>().ok()?;
    let values = scores.clone().detach();
    let mut slopes = Vec::new();
    let mut sum = None;
    let mut start = 0usize;
    for column in columns {
        let targets = match &column {
            Labels::Categorical(y, _) | Labels::Regression(y) => y,
        };
        let [n, len] = targets.dims();
        let end = start.checked_add(len)?;
        if n == 0 || n != rows || len == 0 || end > width || targets.is_tracked() {
            return None;
        }
        let block = values.clone().narrow(1, start, len);
        let (part, shape) = match column {
            Labels::Categorical(y, mask) => {
                if mask.is_some_and(|m| m.dims() != [n, len]) {
                    return None;
                }
                (flex::cross_entropy(&block, &y, mask)?, [n, 1])
            }
            Labels::Regression(y) => (flex::squared(&block, &y)?, [n, len]),
        };
        let mean = Flex::mean(part.values, shape);
        sum = Some(match sum {
            None => mean,
            Some(acc) => Flex::float_add(acc, mean),
        });
        slopes.push((part.slope, shape[0].checked_mul(shape[1])?));
        start = end;
    }
    if start != width {
        return None;
    }
    let mean = sum?;
    let op = <Columns as Backward<Flex, 1>>::prepare::<NoCheckpointing>(Columns, [parent.node()]);
    let out = match op.compute_bound().stateful() {
        OpsKind::Tracked(prep) => prep.finish(slopes, mean),
        OpsKind::UnTracked(prep) => prep.finish(mean),
    };
    Some(Tensor::from_primitive::<Autodiff<Flex>>(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_loss::{mean_cross_entropy, mean_squared_error};
    use burn::tensor::TensorData;

    #[test]
    fn separate_denominators_and_strides_match_three_scatter_gradients()
    -> Result<(), Box<dyn std::error::Error>> {
        let d = crate::Device::flex().autodiff();
        let blocked = Tensor::<2, Bool>::from_data(
            TensorData::new(
                vec![false, true, false, false, false, false, true, false, false],
                [3, 3],
            ),
            &d,
        );
        let class = Tensor::<2>::from_data([[0.4f32, 0., 0.6], [0., 1.2, 0.], [0., 0., 1.]], &d);
        let labels = Tensor::<2>::from_data([[-2.0f32, 1., 0.], [1.5, 1., -2.], [-2., 5., 3.]], &d);
        let run = |combined| -> Result<_, Box<dyn std::error::Error>> {
            let parent = Tensor::<2>::from_data(
                TensorData::new(
                    (0..24).map(|i| i as f32 / 13. - 1.).collect::<Vec<_>>(),
                    [8, 3],
                ),
                &d,
            )
            .require_grad();
            let x = parent.clone().transpose().narrow(1, 1, 6);
            let a = labels.clone().narrow(1, 0, 2);
            let b = labels.clone().narrow(1, 2, 1);
            let mean = if combined {
                mean_columns(
                    &x,
                    [
                        Labels::Regression(a),
                        Labels::Categorical(class.clone(), Some(&blocked)),
                        Labels::Regression(b),
                    ],
                )
                .ok_or("expected the joined derivative")?
            } else {
                mean_squared_error(x.clone().narrow(1, 0, 2), a)
                    + mean_cross_entropy(
                        x.clone().narrow(1, 2, 3),
                        class.clone(),
                        Some(blocked.clone()),
                    )
                    + mean_squared_error(x.clone().narrow(1, 5, 1), b)
            };
            let total = mean * -1.25 + x.sum() * 0.0625;
            let grad = parent
                .grad(&total.clone().backward())
                .ok_or("missing upstream gradient")?;
            Ok((total.inner().into_data(), grad.into_data()))
        };
        assert_eq!(run(true)?, run(false)?);
        Ok(())
    }

    #[test]
    fn a_bad_mask_width_or_tracked_label_never_participates() {
        let device = crate::Device::flex().autodiff();
        let x = Tensor::<2>::zeros([2, 3], &device).require_grad();
        let y = Tensor::<2>::ones([2, 3], &device);
        let mask = Tensor::<2, Bool>::from_data(TensorData::new(vec![false; 4], [2, 2]), &device);
        assert!(mean_columns(&x, [Labels::Categorical(y.clone(), Some(&mask))]).is_none());
        assert!(mean_columns(&x, [Labels::Regression(y.clone().narrow(1, 0, 2))]).is_none());
        assert!(mean_columns(&x, [Labels::Regression(y.require_grad())]).is_none());
    }
}
