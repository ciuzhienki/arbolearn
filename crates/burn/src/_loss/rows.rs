//! Attach a first derivative for each independent prediction row. Burn
//! supplies the upstream weights (including mean and replica scaling),
//! accumulates shared gradients and differentiates the network as usual.
use super::mean::Reduction;
use burn::{
    backend::{DispatchKindConversion, DispatchTensor, tensor::FloatTensor},
    tensor::{Bool, Int, Tensor},
};
use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind, unary},
};

#[derive(Debug)]
struct Rows;

impl<B: Reduction> Backward<B, 1> for Rows {
    type State = (FloatTensor<B>, Option<usize>);

    fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        unary::<B, _>(ops.parents, ops.node, grads, |grad| {
            let (slope, count) = ops.state;
            match count {
                Some(n) => B::weighted(slope, grad, n),
                None => B::float_mul(slope, grad),
            }
        });
    }
}

/// Backend results before adding a single node to the Burn tape.
/// Only the scores participate in differentiation.
pub(super) struct Objective<B: Reduction> {
    pub input: FloatTensor<Autodiff<B>>,
    pub values: FloatTensor<B>,
    pub slope: FloatTensor<B>,
}

impl<B: Reduction> Objective<B>
where
    DispatchTensor: DispatchKindConversion<Autodiff<B>>,
{
    /// Rank one returns the mean. Rank two keeps unreduced losses.
    fn attach<const D: usize>(self, shape: [usize; 2]) -> Tensor<D> {
        const { assert!(D == 1 || D == 2) };
        let op = <Rows as Backward<B, 1>>::prepare::<NoCheckpointing>(Rows, [self.input.node()]);
        let count = (D == 1).then(|| shape[0] * shape[1]);
        let value = if D == 1 {
            B::mean(self.values, shape)
        } else {
            self.values
        };
        let output = match op.compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish((self.slope, count), value),
            OpsKind::UnTracked(prep) => prep.finish(value),
        };
        Tensor::from_primitive::<Autodiff<B>>(output)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Kind<'a> {
    Squared,
    Huber(&'a Tensor<2, Int>),
    Policy(Option<&'a Tensor<2, Bool>>),
}

pub(crate) fn mean_huber(
    scores: &Tensor<2>,
    taken: &Tensor<2, Int>,
    targets: &Tensor<2>,
) -> Option<Tensor<1>> {
    evaluate(scores, targets, Kind::Huber(taken))
}

pub(super) fn cross_entropy<const D: usize>(
    scores: &Tensor<2>,
    targets: &Tensor<2>,
    illegal: Option<&Tensor<2, Bool>>,
) -> Option<Tensor<D>> {
    evaluate(scores, targets, Kind::Policy(illegal))
}

pub(super) fn evaluate<const D: usize>(
    scores: &Tensor<2>,
    targets: &Tensor<2>,
    kind: Kind<'_>,
) -> Option<Tensor<D>> {
    let dims = scores.dims();
    let rows = [dims[0], 1];
    if dims.contains(&0) || !scores.is_autodiff() || targets.is_tracked() {
        return None;
    }
    dims[0].checked_mul(dims[1])?;
    let shape = match kind {
        Kind::Squared if targets.dims() != dims => return None,
        Kind::Squared => dims,
        Kind::Huber(index) if index.dims() != rows || targets.dims() != rows => return None,
        Kind::Policy(mask) if targets.dims() != dims || mask.is_some_and(|x| x.dims() != dims) => {
            return None;
        }
        _ => rows,
    };
    #[cfg(feature = "cpu-fast")]
    if scores.device() == crate::Device::flex() {
        let objective = match kind {
            Kind::Squared => super::flex::squared(scores, targets),
            Kind::Huber(index) => super::flex::selected_huber(scores, index, targets),
            Kind::Policy(mask) => super::flex::cross_entropy(scores, targets, mask),
        }?;
        return Some(objective.attach(shape));
    }
    #[cfg(feature = "cube-loss")]
    // Scores must be tracked. Match the physical device underneath
    // DispatchDevice::Autodiff, then downcast the tracked parent below.
    if crate::_cube::eager_cuda(&scores.device().inner()) {
        return Some(super::cube::evaluate(scores, targets, kind)?.attach(shape));
    }
    None
}
