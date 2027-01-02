//! Record just the gradient for a full batch of search labels.
use super::{Batch, Discrete, Distiller, Error, Labelled, Labels, LatentAction, Learner, Update};
use crate::{
    _capture::{
        Snapshot,
        gradient::{Gradient, policy_inputs},
    },
    _checkpoint::Kind,
};
use burn_cubecl::tensor::CubeTensor;

#[cfg(all(test, not(feature = "cpu"), not(feature = "fusion")))]
mod tests;
#[cfg(all(
    test,
    feature = "profile-graph",
    not(feature = "cpu"),
    not(feature = "fusion")
))]
#[path = "../../../bench/graph/distill.rs"]
mod timing;

fn inputs(batch: &Batch) -> Result<Vec<CubeTensor>, Error> {
    policy_inputs(
        &batch.states,
        &batch.policy,
        &batch.values,
        batch.illegal.as_ref(),
        None,
    )
}

/// Experimental [search teacher](Distiller) for a stream of replay updates.
/// Enable `cuda-graph`, `cube-adam` and `cube-loss`. Construct once using
/// [`TryFrom`] with an eager CUDA [`crate::Mlp`] or [`crate::ResidualNet`].
/// Recording requires a single shard and exclusive access to the CUDA service.
/// Keep the teacher on the same thread and CubeCL stream. Disable native
/// distributed synchronization throughout capture and replay.
///
/// Construction allocates one recorded step at [`crate::ppo::PpoConfig::batch_size`].
/// Use a batch size at most as large as the replay sample count. If every
/// sample is shorter, use [`Distiller`] to avoid recording an unused graph.
///
/// Each [`Learner::update`] validates labels before shuffling. Full batches
/// reuse the captured gradient. Short tails run eagerly. The actor keeps
/// its weights and Adam state after each successful step, including steps
/// before a later failure. Drop this teacher to resume on-policy training
/// with fresh rollouts.
///
/// ```no_run
/// use arbolearn::{rl::{Discrete, Transition, training::ReplayTrainer}, rng::Rng, root::TrainingTargets};
/// use arbolearn_burn::{CategoricalPpo, Error, Mlp, ppo::CudaDistiller};
///
/// type Row = Transition<Discrete<Vec<f32>, usize>, usize, f64, TrainingTargets<usize>>;
/// fn train(actor: &mut CategoricalPpo<Mlp>, replay: &mut ReplayTrainer<Row>, rng: &mut Rng)
///     -> Result<(), Error>
/// {
///     let mut teacher = CudaDistiller::try_from(actor.distiller(rng))?;
///     while replay.update(&mut teacher)?.is_some() {}
///     Ok(())
/// }
/// ```
pub struct CudaDistiller<'a, M, A> {
    gradient: Gradient<M>,
    owner: Distiller<'a, M, A>,
    #[cfg(test)]
    submitted: usize,
}

impl<'a, M: Snapshot, A> TryFrom<Distiller<'a, M, A>> for CudaDistiller<'a, M, A> {
    type Error = Error;

    fn try_from(owner: Distiller<'a, M, A>) -> Result<Self, Error> {
        let agent = &*owner.agent;
        if !crate::_cube::eager_cuda(&agent.device) {
            return Err(Error::Cuda("recording an update without eager CUDA"));
        }
        let config = agent.config;
        let rows = config.batch_size;
        let n = agent.network.inputs();
        let width = agent.network.outputs() - 1;
        if agent.devices.shards(rows)?.count() != 1
            || rows
                .checked_mul(n.max(agent.network.outputs()))
                .ok_or(Error::Dimensions)?
                > u32::MAX as usize / size_of::<f32>()
        {
            return Err(Error::Dimensions);
        }
        // Reuse the real packer with a single private, valid, synthetic label.
        let state = vec![0.; n];
        let masked = agent.kind == Kind::CategoricalPpo;
        let labels = Labels {
            states: vec![&state],
            policy: vec![if masked { 1. / width as f32 } else { 0. }; width],
            illegal: masked.then(|| vec![false; width]),
            values: vec![0.],
        };
        let batch = labels.batch(n, width, &vec![0; rows], &agent.device.clone().autodiff())?;
        let gradient = Gradient::record(
            &agent.device,
            &agent.network,
            inputs(&batch)?,
            move |model| batch.clone().loss(model, config),
        )?;
        Ok(Self {
            gradient,
            owner,
            #[cfg(test)]
            submitted: 0,
        })
    }
}

impl<M, A> CudaDistiller<'_, M, A> {
    fn teach(&mut self, data: Labels<'_>) -> Result<Update, Error>
    where
        M: Snapshot,
    {
        let Distiller { agent, rng } = &mut self.owner;
        let config = agent.config;
        let samples = data.states.len();
        // Check before drawing the first permutation, and again at submission.
        self.gradient.check(&agent.device)?;
        let n = agent.network.inputs();
        let width = agent.network.outputs() - 1;
        let rate = config.learning_rate;
        agent.epochs(samples, rng, |agent, ids| {
            self.gradient.check(&agent.device)?;
            if ids.len() != config.batch_size {
                return agent.teach_batch(&data, ids);
            }
            let batch = data.batch(n, width, ids, &agent.device.clone().autodiff())?;
            let slots = inputs(&batch)?;
            #[cfg(test)]
            {
                self.submitted += 1;
            }
            self.gradient
                .update(&mut agent.network, &mut agent.optimizer, rate, slots)
        })
    }
}

impl<M: Snapshot, S: AsRef<[f32]>, X, R, const D: usize> Learner<Labelled<S, X, R, LatentAction<D>>>
    for CudaDistiller<'_, M, [f32; D]>
{
    type Report = Update;
    type Error = Error;

    fn update(&mut self, rows: &[&Labelled<S, X, R, LatentAction<D>>]) -> Result<Update, Error> {
        self.teach(
            self.owner
                .agent
                .labels(rows.iter().map(|row| (&row.observation, &row.info)))?,
        )
    }
}

impl<M: Snapshot, S: AsRef<[f32]>, X, R> Learner<Labelled<Discrete<S, usize>, X, R, usize>>
    for CudaDistiller<'_, M, usize>
{
    type Report = Update;
    type Error = Error;

    fn update(
        &mut self,
        rows: &[&Labelled<Discrete<S, usize>, X, R, usize>],
    ) -> Result<Update, Error> {
        self.teach(
            self.owner
                .agent
                .labels(rows.iter().map(|row| (&row.observation, &row.info)))?,
        )
    }
}
