//! Record a fixed number of ordinary Burn updates and replay on new groups.
//! Only the sealed adapters own recorded tensors. A diagnostic callback can
//! receive host copies after each synchronized group. Final weights become
//! available only after every group has succeeded.
use super::{Recording, Snapshot};
use crate::{
    _adam::rolling::{Flow, State},
    _cube::{
        raw,
        refresh::{Inputs, finish_vector},
    },
    _parallel::Pending,
    Device, Error, Mlp, MlpWeights, ResidualNet,
};
use burn::tensor::{Tensor, TensorData};
use burn_cubecl::tensor::CubeTensor;
#[path = "groups/banks.rs"]
mod banks;

type Training<M> = (M, State, Tensor<1>);

#[path = "groups/sequence.rs"]
pub(crate) mod sequence;

fn control_row(step: usize, rate: f64, sync: bool) -> Result<[f32; 4], Error> {
    let (bias, epsilon) = crate::_adam::correction(step)?;
    Ok([rate as f32, bias, epsilon, if sync { 1. } else { 0. }])
}

/// The encoder owns the layout. Slots are dedicated storage for one
/// recorded group. Sources are read-only and may share their data.
pub(crate) struct Batches {
    pub(crate) width: usize,
    pub(crate) slots: Vec<CubeTensor>,
    pub(crate) sources: Vec<Vec<CubeTensor>>,
}

impl Batches {
    pub(crate) fn check(steps: usize, width: usize) -> Result<(), Error> {
        if steps == 0 {
            return Err(Error::EmptyBatch);
        }
        if width == 0
            || !steps.is_multiple_of(width)
            || width > u32::MAX as usize / (4 * size_of::<f32>())
            || steps > i32::MAX as usize
        {
            return Err(Error::Dimensions);
        }
        Ok(())
    }
}

pub(crate) struct Group<T> {
    // None only after copying this group's fixed examples into private slots.
    inputs: Option<Vec<CubeTensor>>,
    schedule: CubeTensor,
    pub(crate) reports: Vec<T>,
}

impl<T> Group<T> {
    fn stage(&self, schedule: &CubeTensor, slots: &[CubeTensor]) -> Result<Inputs, Error> {
        let mut refresh = Inputs::default();
        refresh.push(schedule, self.schedule.clone())?;
        let Some(inputs) = &self.inputs else {
            return Ok(refresh);
        };
        if inputs.len() != slots.len() {
            return Err(Error::Dimensions);
        }
        for (dst, src) in slots.iter().zip(inputs) {
            refresh.push(dst, src.clone())?;
        }
        Ok(refresh)
    }
}

pub(crate) struct Groups<M, T> {
    run: Recording<Training<M>>,
    target: Option<M>,
    frozen: Option<Vec<CubeTensor>>,
    entry: State,
    init: State,
    inputs: Vec<CubeTensor>,
    schedule: CubeTensor,
    width: usize,
    pub(crate) groups: Vec<Group<T>>,
    // Optional private slots followed by the recorded output. A lone
    // group already returns every loss with a single host read.
    reports: Vec<CubeTensor>,
    complete: bool,
}

fn controls(values: Vec<f32>, width: usize, device: &Device) -> Result<CubeTensor, Error> {
    let tensor = Tensor::<2>::from_data(TensorData::new(values, [width, 4]), device);
    raw(&tensor).ok_or(Error::Dimensions)
}

impl<M: Snapshot + Sync, T: Copy> Groups<M, T> {
    /// A new fit always restarts from the same online parameters with
    /// zero moments. If used, the target starts equal to the online model.
    ///
    /// # Safety
    ///
    /// All tensors captured by the loss must be the private model and
    /// target, private views pinned by `slots`, or recording temporaries.
    /// Slots must be disjoint from each other, the source batches and
    /// model state. The loss must use the models only in this invocation. It
    /// must never expose a tensor or retain any aliases after recording.
    pub(crate) unsafe fn record(
        device: &Device,
        initial: &M,
        bootstrap: Option<&M>,
        rate: f64,
        batches: Batches,
        mut report: impl FnMut(u64) -> (T, bool),
        mut loss: impl FnMut(usize, &M, Option<&M>) -> Result<Tensor<1>, Error> + Send,
    ) -> Result<Self, Error> {
        let Batches {
            slots,
            width,
            sources,
        } = batches;
        let steps = sources.len().checked_mul(width).ok_or(Error::Dimensions)?;
        Batches::check(steps, width)?;
        crate::_network::check_rate(rate)?;
        if !crate::_cube::eager_cuda(device) {
            return Err(Error::Cuda("recording a group without eager CUDA"));
        }
        let mut groups = Vec::with_capacity(sources.len());
        let mut total = 0;
        for inputs in sources {
            if inputs.is_empty() || inputs.len() != slots.len() {
                return Err(Error::Dimensions);
            }
            let mut reports = Vec::with_capacity(width);
            let mut values = Vec::with_capacity(4 * width);
            for _ in 0..width {
                total += 1;
                let (item, sync) = report(total as u64);
                if sync && bootstrap.is_none() {
                    return Err(Error::Dimensions);
                }
                values.extend(control_row(total, rate, sync)?);
                reports.push(item);
            }
            groups.push(Group {
                inputs: Some(inputs),
                schedule: controls(values, width, device)?,
                reports,
            });
        }

        // Neutral controls during warmup and capture. Parameter and
        // moment banks are disjoint, even if valid() shared the source.
        let schedule = controls([0.0f32, 1., 1., 0.].repeat(width), width, device)?;
        for group in &groups {
            if group
                .inputs
                .as_ref()
                .ok_or(Error::Dimensions)?
                .iter()
                .any(|src| src.handle.stream != schedule.handle.stream)
            {
                return Err(Error::Dimensions);
            }
            group.stage(&schedule, &slots)?.validate()?;
        }
        let model = banks::private(initial, true)?;
        let target = bootstrap.map(|m| banks::private(m, false)).transpose()?;
        let online = banks::parameters(&model)?;
        let frozen = target.as_ref().map(banks::frozen).transpose()?;
        let original = banks::copies(&online)?;
        let zeros = banks::zeros_like(&online)?;
        let first = banks::copies(&zeros)?;
        let second = banks::copies(&zeros)?;
        let mut banks = vec![&original[..], &zeros, &online, &first, &second];
        if let Some(params) = &frozen {
            banks.push(params);
        }
        banks::disjoint(&banks)?;
        let entry: State = online
            .into_iter()
            .zip(first)
            .zip(second)
            .map(|((x, m), v)| [x, m, v])
            .collect();
        let init: State = original
            .into_iter()
            .zip(zeros)
            .map(|(x, z)| [x, z.clone(), z])
            .collect();
        let run = Recording::new(device, || {
            let mut current = model.clone();
            let (mut flow, mut optimizer) = Flow::new(&entry, frozen.as_deref(), &schedule)?;
            let mut pending = Pending::new(width);
            for i in 0..width {
                let loss = loss(i, &current, target.as_ref())?;
                current = pending.scheduled(current, &mut optimizer, rate, loss, &mut flow)?;
            }
            let losses = pending.into_vector(&current)?;
            Ok((current, flow.state, losses))
        })?;
        Ok(Self {
            run,
            target,
            frozen,
            entry,
            init,
            inputs: slots,
            schedule,
            width,
            groups,
            reports: Vec::new(),
            complete: false,
        })
    }

    /// Save all earlier reports during the following input refresh.
    /// Allocate only at setup. Keep the last group in its original slot.
    pub(crate) fn defer_losses(&mut self) -> Result<(), Error> {
        use burn::backend::{DType, TensorMetadata};
        self.run.check_stream()?;
        if self.groups.len() <= 1 || !self.reports.is_empty() {
            return Ok(());
        }
        let report = raw(&self.run.output.2).ok_or(Error::Output)?;
        if report.meta.shape().as_slice() != [self.width] || report.dtype != DType::F32 {
            return Err(Error::Output);
        }
        let mut reports = Vec::with_capacity(self.groups.len());
        for _ in 1..self.groups.len() {
            reports.push(CubeTensor::new_contiguous(
                report.client.clone(),
                report.device.clone(),
                report.shape(),
                report.client.empty(self.width * size_of::<f32>()),
                DType::F32,
            ));
        }
        reports.push(report);
        let mut banks = vec![reports.as_slice()];
        banks.extend(self.run.output.1.iter().map(|state| state.as_slice()));
        if let Some(target) = &self.frozen {
            banks.push(target);
        }
        banks::disjoint(&banks)?;
        self.reports = reports;
        Ok(())
    }

    fn refresh(&self, init: &State, i: usize, group: &Group<T>) -> Result<Inputs, Error> {
        if group.reports.len() != self.width {
            return Err(Error::Output);
        }
        let mut refresh = group.stage(&self.schedule, &self.inputs)?;
        // Always restore parameters and moments, including supervised
        // networks with no bootstrap target.
        let state = if i == 0 { init } else { &self.run.output.1 };
        for (dst, src) in self.entry.iter().zip(state) {
            for (out, value) in dst.iter().zip(src) {
                refresh.push(out, value.clone())?;
            }
        }
        if i == 0
            && let Some(frozen) = &self.frozen
        {
            for (target, [x, ..]) in frozen.iter().zip(state) {
                refresh.push(target, x.clone())?;
            }
        }

        Ok(refresh)
    }

    // A fixed fit uses its initial state and needs only the losses.
    // A continuing learner supplies a checked state in the same order and
    // copies the outputs it needs before the common completion barrier.
    fn deferred(
        &self,
        init: &State,
        groups: &[Group<T>],
        export: impl FnOnce() -> Result<Vec<CubeTensor>, Error>,
    ) -> Result<(Vec<f32>, Vec<CubeTensor>), Error> {
        use crate::{_capture::SyncOnFailure, _cube::refresh::finish_reports};
        if groups.is_empty() || groups.len() > self.groups.len() || init.len() != self.entry.len() {
            return Err(Error::Dimensions);
        }
        // The last report lives in the recording itself. Earlier reports
        // occupy distinct storage even if the same input group recurs.
        let reports = if groups.len() == 1 {
            &[][..]
        } else {
            let skip = self
                .reports
                .len()
                .checked_sub(groups.len())
                .ok_or(Error::Output)?;
            self.reports.get(skip..).ok_or(Error::Output)?
        };
        let frozen = self.frozen.as_deref().unwrap_or_default();
        let state = &self.run.output.1;
        let writes = || state.iter().flatten().chain(frozen);
        self.run.stream.executes(|| {
            // On failure, complete queued copies before releasing any exports.
            let saved;
            let guard = SyncOnFailure(&self.run.device);
            for (i, group) in groups.iter().enumerate() {
                let mut refresh = self.refresh(init, i, group)?;
                if i > 0 {
                    let dst = reports.get(i - 1).ok_or(Error::Output)?;
                    refresh.push(dst, reports.last().ok_or(Error::Output)?.clone())?;
                }
                // SAFETY: as in read_refreshed, every input is private.
                // The refresh consumes the previous state and saves its
                // report on this stream before the next graph overwrites
                // either. Check target writes too, even on a skipped sync.
                // All buffers outlive the final read or the failure guard.
                unsafe {
                    self.run.enqueue(|start| {
                        refresh.upload(|| {
                            if i > 0 {
                                let report = reports.last().ok_or(Error::Output)?;
                                report
                                    .client
                                    .check(writes().chain([report]).map(|x| &x.handle))
                                    .map_err(|_| {
                                        Error::Cuda("replaying grouped optimizer writes")
                                    })?;
                            }
                            start.submit()
                        })
                    })?;
                }
            }
            saved = export()?;
            let outputs = state.iter().flatten().chain(frozen.iter()).chain(&saved);
            let losses = if reports.is_empty() {
                finish_vector(&self.run.output.2, self.width, outputs)?
            } else {
                finish_reports(reports, self.width, outputs)?
            };
            std::mem::forget(guard);
            Ok((losses, saved))
        })
    }

    pub(crate) fn fit<R>(&mut self, combine: impl Fn(T, f32) -> R) -> Result<Vec<R>, Error> {
        if !self.reports.is_empty() {
            self.complete = false;
            self.run.check_stream()?;
            let (losses, _) = self.deferred(&self.init, &self.groups, || Ok(Vec::new()))?;
            let steps = self.groups.iter().flat_map(|group| group.reports.iter());
            let reports = steps
                .zip(losses)
                .map(|(&step, loss)| combine(step, loss))
                .collect();
            self.complete = true;
            return Ok(reports);
        }
        let mut reports = Vec::with_capacity(self.groups.len() * self.width);
        self.synchronized::<Error>(|_, steps, losses| {
            reports.extend(
                steps
                    .iter()
                    .zip(losses)
                    .map(|(&step, &loss)| combine(step, loss)),
            );
            Ok(())
        })?;
        Ok(reports)
    }

    // Only this module may inspect a live recorded model. Keep callbacks
    // that receive it private and never let tensors escape the recording.
    fn synchronized<E: From<Error>>(
        &mut self,
        mut collect: impl FnMut(&M, &[T], &[f32]) -> Result<(), E>,
    ) -> Result<(), E> {
        self.complete = false;
        self.run.check_stream()?;
        for (i, group) in self.groups.iter().enumerate() {
            let refresh = self.refresh(&self.init, i, group)?;
            let frozen = self.frozen.as_deref().unwrap_or_default();
            // SAFETY: record requires private slots and no escaped aliases.
            // The previous state is read before replay can overwrite it.
            // A same-stream loss read completes every scheduled write.
            let losses = unsafe {
                self.run.read_refreshed(refresh, |(_, output, report)| {
                    let writes = output.iter().flatten().chain(frozen);
                    finish_vector(report, self.width, writes)
                })?
            };
            collect(&self.run.output.0, &group.reports, &losses)?;
        }
        self.complete = true;
        Ok(())
    }

    fn completed(&self) -> Result<(), Error> {
        self.run.check_stream()?;
        self.complete.then_some(()).ok_or(Error::Output)
    }
}

impl Groups<ResidualNet, ()> {
    pub(crate) fn trace<E: From<Error>>(
        &mut self,
        mut emit: impl FnMut(usize, &[f32], &[f32]) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut step = 0;
        self.synchronized(|model, _, losses| {
            let weights = model.export()?;
            step += losses.len();
            emit(step, losses, &weights)
        })
    }
}

impl<T: Copy> Groups<Mlp, T> {
    pub(crate) fn values(
        &self,
        observations: &[&arbolearn::rl::Discrete<&[f32], usize>],
    ) -> Result<Vec<Vec<f64>>, Error> {
        self.completed()?;
        // A subsequent replay can overwrite these buffers. Consume the
        // inference view here and let only host scores escape this borrow.
        crate::dqn::QPolicy::snapshot(
            &self.run.output.0,
            &self.run.device,
            arbolearn::root::Rule::Argmax,
        )
        .values(observations)
    }

    pub(crate) fn weights(&self) -> Result<MlpWeights, Error> {
        self.completed()?;
        self.run.output.0.export()
    }
    pub(crate) fn target_weights(&self) -> Result<MlpWeights, Error> {
        self.completed()?;
        self.target.as_ref().ok_or(Error::Output)?.export()
    }
}

impl<T: Copy> Groups<ResidualNet, T> {
    #[cfg(all(test, not(feature = "cpu"), not(feature = "fusion")))]
    pub(crate) fn target_weights(&self) -> Result<Vec<f32>, Error> {
        self.completed()?;
        self.target.as_ref().ok_or(Error::Output)?.export()
    }

    pub(crate) fn weights(&self) -> Result<Vec<f32>, Error> {
        self.completed()?;
        self.run.output.0.export()
    }
}
