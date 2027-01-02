//! Replay a fixed schedule of masked DQN training groups. The reusable
//! recording owns all model state, including the live target network.
use super::{
    _batch::{Stack, Target},
    DqnConfig, PreparedBatch, Update,
    profile::{Replay, prepare},
};
use crate::{
    _capture::groups::{Batches, Groups},
    Device, Error, Mlp, MlpWeights,
};

pub struct RollingReplay(Groups<Mlp, Update>);

impl RollingReplay {
    /// Keep all losses on the recording stream until the entire fit ends.
    pub fn defer_losses(&mut self) -> Result<(), Error> {
        self.0.defer_losses()
    }

    pub fn record(
        initial: &MlpWeights,
        device: &Device,
        config: DqnConfig,
        inputs: Vec<PreparedBatch>,
        width: usize,
    ) -> Result<Self, Error> {
        Batches::check(inputs.len(), width)?;
        // One recording owns a fixed layout across every group,
        // even when no successor needs the target network.
        if inputs.array_windows().any(|[a, b]| a.rows() != b.rows()) {
            return Err(Error::Dimensions);
        }
        let learner = prepare(initial, device, config, &inputs)?;
        let mut rows = Vec::with_capacity(inputs.len());
        for sample in &inputs {
            rows.push(sample.data.single().ok_or(Error::Dimensions)?);
        }
        let live = rows.iter().copied().find(|row| row.uses_target());
        let mut sources = Vec::with_capacity(rows.len() / width);
        let mut first = None;
        for chunk in rows.chunks_exact(width) {
            let mut packed = Vec::with_capacity(width);
            for batch in chunk {
                packed.push(batch.dense_snapshot(device, live)?);
            }
            let slab = Stack::pack(&packed)?;
            sources.push(slab.recorded_inputs()?);
            if first.is_none() {
                first = Some(slab.private_snapshot()?);
            }
        }
        let private = first.ok_or(Error::EmptyBatch)?;
        let slots = private.recorded_inputs()?;
        let views = private.views(width)?;
        // SAFETY: all views are backed by the private stack in slots.
        // Only the sealed batch loss receives the two recording models.
        let fit = unsafe {
            Groups::record(
                device,
                learner.model(),
                Some(learner.target()),
                config.learning_rate,
                Batches {
                    width,
                    slots,
                    sources,
                },
                |step| {
                    let update = Update::new(step, config.sync_every, 0.);
                    (update, update.synced)
                },
                |i, current, target| {
                    let target = Target::Independent(target.ok_or(Error::Dimensions)?);
                    let view = views.get(i).ok_or(Error::Dimensions)?;
                    #[cfg(feature = "cube-lt")]
                    if let Some(rows) = &view.joint {
                        return view.batch.joint_loss(current, target, rows);
                    }
                    view.batch.loss(current, Some(target), None)
                },
            )?
        };
        Ok(Self(fit))
    }
}

impl Replay for RollingReplay {
    fn fit(&mut self) -> Result<Vec<Update>, Error> {
        self.0.fit(|step, loss| Update { loss, ..step })
    }
    fn values(
        &self,
        observations: &[&arbolearn::rl::Discrete<&[f32], usize>],
    ) -> Result<Vec<Vec<f64>>, Error> {
        self.0.values(observations)
    }
    fn weights(&self) -> Result<MlpWeights, Error> {
        self.0.weights()
    }
    fn target_weights(&self) -> Result<MlpWeights, Error> {
        self.0.target_weights()
    }
}

#[cfg(all(test, not(feature = "cpu"), not(feature = "fusion")))]
#[path = "rolling/tests.rs"]
mod tests;
