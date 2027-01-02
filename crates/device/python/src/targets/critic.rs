//! Apply a scalar critic on the backend holding the policy.
use super::{Backend, Cpu, Error, NativeRootBatch};
type DecisionBatch = arbolearn_device::DecisionBatch<arbolearn_device::SharedColumn>;
#[cfg(feature = "cuda")]
use arbolearn_device::cuda::{CudaDecisionBatch, CudaRootBatch};

impl NativeRootBatch {
    fn cpu_critic(&self, policy: &DecisionBatch) -> Result<&Cpu, Error> {
        match &self.backend {
            Backend::Cpu(cpu) if cpu.actions == policy.shape().1 => Ok(cpu),
            Backend::Cpu(_) => Err(Error::Dimensions),
            #[cfg(feature = "cuda")]
            Backend::Cuda(_) => Err(Error::Config),
        }
    }

    pub(crate) fn attach_cpu(
        &self,
        policy: &DecisionBatch,
        workers: usize,
    ) -> Result<DecisionBatch, Error> {
        let cpu = self.cpu_critic(policy)?;
        policy.revalue(
            cpu.critic.as_ref().unwrap_or(&cpu.scores).clone(),
            cpu.mask.clone(),
            workers,
        )
    }

    pub(crate) fn evaluate_cpu(
        &self,
        policy: &DecisionBatch,
        workers: usize,
    ) -> Result<Vec<f64>, Error> {
        let cpu = self.cpu_critic(policy)?;
        policy.critic_values(
            cpu.critic.as_ref().unwrap_or(&cpu.scores),
            cpu.mask.as_deref().map(Vec::as_slice),
            workers,
        )
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn apply_cuda<R>(
        &self,
        policy: &CudaDecisionBatch,
        evaluate: impl FnOnce(&CudaDecisionBatch, &CudaRootBatch) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let Backend::Cuda(device) = &self.backend else {
            return Err(Error::Config);
        };
        let critic = device
            .lock()
            .map_err(|_| Error::Device("unavailable CUDA workspace".into()))?;
        evaluate(policy, &critic)
    }
}
