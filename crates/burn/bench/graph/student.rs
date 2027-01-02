//! Fresh fits of search policy and value heads on a fixed replay.
//! This experiment discards optimizer history and leaves the caller
//! unchanged. Ordinary learner updates can continue independently.
use super::{PolicyValue, PreparedBatch, Snapshot};
use crate::{_capture::groups::Groups, Error, Mlp, MlpWeights, ResidualNet};

/// A private CUDA recording. No device tensors escape to the caller.
pub struct Student<M>(Groups<M, ()>);

fn record<M: Snapshot + Sync, C>(
    agent: &PolicyValue<M, C>,
    data: &[PreparedBatch],
    width: usize,
) -> Result<Student<M>, Error> {
    Ok(Student(Groups::labelled(agent, data, width)?))
}

macro_rules! student {
    ($model:ty,$output:ty) => {
        impl Student<$model> {
            /// Record groups of equal width for compatible resident batches.
            pub fn record<C>(
                agent: &PolicyValue<$model, C>,
                data: &[PreparedBatch],
                width: usize,
            ) -> Result<Self, Error> {
                record(agent, data, width)
            }
            /// Reset private parameters and moments. Read every pre-update loss together at the end.
            pub fn fit(&mut self) -> Result<Vec<f32>, Error> {
                self.0.fit(|(), loss| loss)
            }
            /// Copy the coefficients of the latest successful fit to the host.
            pub fn weights(&self) -> Result<$output, Error> {
                self.0.weights()
            }
        }
    };
}
student!(Mlp, MlpWeights);
student!(ResidualNet, Vec<f32>);

impl Student<ResidualNet> {
    /// Audit one fresh fit. After each group, receive the completed step
    /// count, the group's pre-update losses and the post-update weights.
    /// Each callback synchronizes with the device. Ordinary fits retain
    /// their single loss read at the end.
    ///
    /// # Errors
    ///
    /// A failed replay, export or callback stops the fit. Earlier callbacks
    /// may have run. The next fit starts from the original parameters.
    pub fn trace<E: From<Error>>(
        &mut self,
        emit: impl FnMut(usize, &[f32], &[f32]) -> Result<(), E>,
    ) -> Result<(), E> {
        self.0.trace(emit)
    }
}
