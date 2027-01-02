use super::Dqn;
use crate::Mlp;
use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::Tensor;

impl<M: Clone> Dqn<M> {
    // The staged update borrows the original learner exclusively. It can
    // keep using its tape, while weights and Adam moments use copy-on-write.
    pub(super) fn stage(&self) -> Self {
        Self {
            device: self.device.clone(),
            config: self.config,
            online: self.online.clone(),
            target: self.target.clone(),
            optimizer: self.optimizer.clone(),
            devices: self.devices.clone(),
            updates: self.updates,
        }
    }
}

// The copy stays on the same device. Module::fork records a transfer on
// the source graph before it detaches the result. Repeated copies would
// keep these unused branches alive as long as the source is in use.
struct FreshTape;

impl ModuleMapper for FreshTape {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(Tensor::detach)
    }
}

// Independent learners also need independent tapes. Custom modules can
// have shared mutable buffers, so only promise this for the built-in MLP.
impl Clone for Dqn<Mlp> {
    fn clone(&self) -> Self {
        let mut copy = self.stage();
        copy.online = copy.online.map(&mut FreshTape);
        copy
    }
}
