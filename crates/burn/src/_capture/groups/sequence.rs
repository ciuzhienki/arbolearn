//! Fixed groups for any sealed learner whose labels are already available.
//! A separate prefix captures one real update and supplies the initial Adam
//! state of the suffix. A successful start is consumed by exactly one finish.

use super::{Batches, Groups, Snapshot, control_row, controls};
use crate::{
    _capture::gradient::{Labelled, Private, local_training},
    Error, Mlp, MlpWeights,
};

#[path = "column.rs"]
pub(crate) mod column;
#[path = "sequence/window.rs"]
pub(crate) mod window;

type Loss<M> = Box<dyn Fn(&M) -> Result<burn::tensor::Tensor<1>, Error> + Send>;

/// Exactly one private set of slots and one loss per recorded step.
pub(crate) struct Frames<M> {
    pub(crate) batches: Batches,
    pub(crate) losses: Vec<Loss<M>>,
}

impl<M> Frames<M> {
    fn separate<A: Labelled<Model = M>>(
        learner: &A,
        data: &[A::Batch],
        width: usize,
    ) -> Result<Self, Error> {
        let example = data.first().ok_or(Error::EmptyBatch)?;
        let mut sources = Vec::with_capacity(data.len() / width);
        let Private {
            layout,
            inputs,
            loss,
        } = learner.private(example)?;
        for group in data.chunks_exact(width) {
            let mut src = Vec::new();
            for batch in group {
                src.extend(learner.sources(&layout, batch)?);
            }
            sources.push(src);
        }
        let mut slots: Vec<_> = inputs.into();
        let mut losses = Vec::with_capacity(width);
        losses.push(loss);
        for _ in 1..width {
            let frame = learner.private(example)?;
            slots.extend(frame.inputs);
            losses.push(frame.loss);
        }
        Ok(Self {
            batches: Batches {
                width,
                slots,
                sources,
            },
            losses,
        })
    }
}

impl<M: Snapshot + Sync> Groups<M, ()> {
    pub(crate) fn labelled<A: Labelled<Model = M>>(
        learner: &A,
        data: &[A::Batch],
        width: usize,
    ) -> Result<Self, Error> {
        Self::labelled_with(learner, data, width, false)
    }

    fn labelled_with<A: Labelled<Model = M>>(
        learner: &A,
        data: &[A::Batch],
        width: usize,
        pack: bool,
    ) -> Result<Self, Error> {
        Batches::check(data.len(), width)?;
        local_training()?;
        let device = learner.device();
        if !crate::_cube::eager_cuda(device) {
            return Err(Error::Cuda("recording a sequence without eager CUDA"));
        }
        let packed = if pack && width > 1 && data.len() > width {
            learner.columns(data, width)?
        } else {
            None
        };
        let Frames { batches, losses } = match packed {
            Some(frames) => frames,
            None => Frames::separate(learner, data, width)?,
        };
        // SAFETY: Labelled supplies disjoint private slots for both layouts.
        // Each loss reads only views of these slots and retains no model aliases.
        let mut groups = unsafe {
            Self::record(
                device,
                learner.model(),
                None,
                learner.rate(),
                batches,
                |_| ((), false),
                move |i, model, _| losses.get(i).ok_or(Error::Dimensions)?(model),
            )?
        };
        groups.defer_losses()?;
        if let [only] = &mut groups.groups[..] {
            // One group owns the same immutable examples for every replay.
            // Bind them once after recording. Keep the private slots pinned.
            // The schedule, parameters and moments still change at replay.
            let guard = crate::_capture::SyncOnFailure(device);
            only.stage(&groups.schedule, &groups.inputs)?
                .upload(|| Ok(()))?;
            device
                .sync()
                .map_err(|_| Error::Cuda("binding recorded batches"))?;
            std::mem::forget(guard);
            only.inputs = None;
        }
        Ok(groups)
    }
}

#[derive(PartialEq)]
enum Phase {
    Empty,
    Started,
    Finished,
}

/// Both recordings stay private and cannot be moved out separately.
/// The suffix holds read handles into the prefix outputs. Drop it first.
struct Split<M> {
    suffix: Option<Groups<M, ()>>,
    prefix: Groups<M, ()>,
    phase: Phase,
}

impl<M: Snapshot + Sync> Split<M> {
    fn record<A: Labelled<Model = M>>(
        learner: &A,
        data: &[A::Batch],
        width: usize,
        pack: bool,
    ) -> Result<Self, Error> {
        let (first, tail) = data.split_first().ok_or(Error::EmptyBatch)?;
        if width == 0 || data.len() > i32::MAX as usize || !tail.len().is_multiple_of(width) {
            return Err(Error::Dimensions);
        }
        let prefix = Groups::labelled(learner, std::slice::from_ref(first), 1)?;
        let suffix = if tail.is_empty() {
            None
        } else {
            let mut next = Groups::labelled_with(learner, tail, width, pack)?;
            // Training resumes on step two. Rebase the correction, never
            // the rate or the contents of the resident training batches.
            let mut step = 1;
            for group in &mut next.groups {
                let mut schedule = Vec::with_capacity(4 * width);
                for _ in 0..width {
                    step += 1;
                    schedule.extend(control_row(step, learner.rate(), false)?);
                }
                group.schedule = controls(schedule, width, learner.device())?;
            }
            if next.entry.len() != prefix.run.output.1.len() || next.run.stream != prefix.run.stream
            {
                return Err(Error::Dimensions);
            }
            // The ordinary first refresh copies all three tensors of
            // every parameter into disjoint private slots. It cannot
            // overwrite prefix outputs, even if the suffix fails.
            next.init.clone_from(&prefix.run.output.1);
            Some(next)
        };
        Ok(Self {
            suffix,
            prefix,
            phase: Phase::Empty,
        })
    }

    fn start(&mut self) -> Result<f32, Error> {
        self.phase = Phase::Empty;
        local_training()?;
        let loss = self.prefix.fit(|(), x| x)?.pop().ok_or(Error::Output)?;
        self.phase = Phase::Started;
        Ok(loss)
    }

    fn finish(&mut self) -> Result<Vec<f32>, Error> {
        if self.phase != Phase::Started {
            return Err(Error::Output);
        }
        self.phase = Phase::Empty;
        local_training()?;
        self.prefix.completed()?;
        let losses = match &mut self.suffix {
            Some(next) => next.fit(|(), x| x)?,
            None => Vec::new(),
        };
        self.phase = Phase::Finished;
        Ok(losses)
    }
}

/// Private recording of a fresh supervised fit, with one separate first
/// update and a single completion point for all remaining updates.
pub struct Sequence(Split<Mlp>);

impl Sequence {
    /// Capture without consuming any prior optimizer state. As in Student,
    /// every fit starts with the supplied model and zero Adam moments.
    pub fn record(
        learner: &crate::supervised::Supervised<Mlp>,
        batches: &[crate::supervised::PreparedBatch],
        width: usize,
    ) -> Result<Self, Error> {
        Ok(Self(Split::record(learner, batches, width, false)?))
    }

    /// Pack changing groups of features and targets before capture. A prefix,
    /// a single fixed group or a one-step recording keeps the ordinary layout.
    ///
    /// # Errors
    ///
    /// Rejects invalid layouts, unsupported column sizes and copied views.
    pub fn record_packed(
        learner: &crate::supervised::Supervised<Mlp>,
        batches: &[crate::supervised::PreparedBatch],
        width: usize,
    ) -> Result<Self, Error> {
        Ok(Self(Split::record(learner, batches, width, true)?))
    }

    /// Restart the private fit. Return the loss on the first batch.
    pub fn start(&mut self) -> Result<f32, Error> {
        self.0.start()
    }

    /// Continue from the prefix, consume it once, and return all later losses.
    pub fn finish(&mut self) -> Result<Vec<f32>, Error> {
        self.0.finish()
    }

    fn completed(&self) -> Result<&Groups<Mlp, ()>, Error> {
        if self.0.phase != Phase::Finished {
            return Err(Error::Output);
        }
        let groups = self.0.suffix.as_ref().unwrap_or(&self.0.prefix);
        groups.completed()?;
        Ok(groups)
    }

    /// Only host copies may escape the recording.
    pub fn weights(&self) -> Result<MlpWeights, Error> {
        self.completed()?.weights()
    }

    /// Read one prediction batch without exporting the model.
    pub fn predict(&self, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, Error> {
        let groups = self.completed()?;
        let model = crate::_inference::Inference::new(&groups.run.output.0, &groups.run.device);
        let scores = model.features(rows.iter().map(Ok))?;
        Ok(scores
            .chunks_exact(model.outputs)
            .map(<[f32]>::to_vec)
            .collect())
    }
}
