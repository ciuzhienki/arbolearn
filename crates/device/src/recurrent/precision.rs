//! Resolve the tree scalar once before allocating or calling the model.
use super::{
    BatchedModel, CallbackError, Expansion, Recurrent, StateScalar, TransitionBatch, TypedDynamics,
};
use crate::{Config, Error, Root, results::Output};
use std::hash::Hash;

// Expose the same two concrete precisions as PackedTable. Only the
// dispatcher needs the internal output and retention protocol.
#[allow(
    private_bounds,
    reason = "the private supertrait seals the available precisions"
)]
pub trait Engine: crate::plan::Precision + Dispatch {}
impl Engine for f32 {}
impl Engine for f64 {}

pub(crate) trait Dispatch: Sized {
    fn execute<M: TypedDynamics<S>, S: StateScalar, T: Output>(
        model: &Recurrent<M, Self, S>,
        roots: &[Root],
        config: Config,
        workers: usize,
    ) -> Result<T, Error>;

    fn callback<S, E, T: Output, K: Eq + Hash>(
        model: &BatchedModel<S, Self>,
        roots: &[Root],
        config: Config,
        key: Option<&dyn Fn(&S) -> K>,
        predict: &mut impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<T, CallbackError<E>>;
}
