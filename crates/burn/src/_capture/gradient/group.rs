//! Reuse the recorded gradient across one private optimizer transaction.
//! The next input refresh saves the preceding loss before overwriting it.
use super::{Gradient, Slots, Snapshot, raw};
use crate::{_adam::parameters, _capture::SyncOnFailure, _cube::refresh, Error};
use burn::{
    backend::{DType, TensorMetadata},
    optim::ModuleOptimizer,
};
use burn_cubecl::tensor::CubeTensor;

pub(crate) struct Group<'a, M> {
    gradient: &'a mut Gradient<M>,
    expected: usize,
    submitted: usize,
    scalar: CubeTensor,
    saved: Vec<CubeTensor>,
    checks: Vec<CubeTensor>,
}

impl<M: Snapshot> Gradient<M> {
    // The owner stages its own copy of the learner, including moments and
    // target clock. Never publish that copy until every report is valid.
    pub(crate) fn fit(
        &mut self,
        steps: usize,
        mut submit: impl FnMut(&mut Group<'_, M>, usize) -> Result<(), Error>,
    ) -> Result<Vec<f32>, Error> {
        if steps == 0 {
            return Err(Error::EmptyBatch);
        }
        self.run.check_stream()?;
        self.run.stream.executes(|| {
            let device = self.run.device.clone();
            let scalar = raw(&self.run.output.0).ok_or(Error::Output)?;
            let mut group = Group {
                gradient: self,
                expected: steps,
                submitted: 0,
                scalar,
                saved: Vec::with_capacity(steps),
                checks: Vec::new(),
            };
            // Keep the recording and all saved results alive through completion.
            // On error or unwind wait before releasing the group's storage.
            let guard = SyncOnFailure(&device);
            for i in 0..steps {
                submit(&mut group, i)?;
                if group.submitted != i + 1 {
                    return Err(Error::Output);
                }
            }
            group.saved.push(group.scalar.clone());
            let losses = refresh::finish_group(&group.saved, group.checks.iter())?;
            std::mem::forget(guard);
            Ok(losses)
        })
    }
}

impl<M: Snapshot> Group<'_, M> {
    pub(crate) fn step(
        &mut self,
        model: &mut M,
        optimizer: &mut ModuleOptimizer,
        rate: f64,
        sources: impl IntoIterator<Item = CubeTensor>,
    ) -> Result<(), Error> {
        if self.submitted >= self.expected {
            return Err(Error::Dimensions);
        }
        let (mut inputs, grads) = self.gradient.prepare(model, sources)?;
        if self.submitted > 0 {
            // A clone would still point at the graph output. Allocate one
            // independent scalar. Upload checks its write with the other
            // slots before it allows the next replay onto the stream.
            let src = &self.scalar;
            let dst = CubeTensor::new_contiguous(
                src.client.clone(),
                src.device.clone(),
                src.shape(),
                src.client.empty(size_of::<f32>()),
                DType::F32,
            );
            inputs.push(&dst, src.clone())?;
            self.saved.push(dst);
        }
        // SAFETY: fit exclusively borrows this recording. The optimizer
        // and loss copy consume the previous outputs on the same stream
        // before the next launch can overwrite them. Neither the gradient
        // buffers nor the loss escape. fit waits even on early return.
        let run = &self.gradient.run;
        unsafe { run.enqueue(|start| inputs.upload(|| start.submit()))? };
        let (next, seed) =
            self.gradient
                .roots
                .optimize(model, optimizer, rate, grads, &run.output.0)?;
        self.checks.extend(seed);
        if parameters::needs_check(rate, false) {
            parameters::validate(&next)?;
        }
        self.submitted += 1;
        if self.submitted == self.expected {
            // Every intermediate parameter feeds the next checked input
            // refresh. The last step has no successor to check its writes.
            for (_, output) in Slots::of(&next)?.0 {
                self.checks.push(output.ok_or(Error::Dimensions)?);
            }
        }
        *model = next;
        Ok(())
    }
}
