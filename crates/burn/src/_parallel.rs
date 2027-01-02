//! Synchronous data parallelism. A learner owns one optimizer, even when the model has replicas.

use crate::_adam::parameters;
use crate::{Device, Error};
use burn::module::Module;
use burn::optim::{GradientsAccumulator, GradientsParams, ModuleOptimizer};
use burn::tensor::{Tensor, Transaction};
use std::ops::Range;

/// Importance weights apply before the batch mean, with the original
/// denominator. Validate the full batch before splitting across replicas.
pub(crate) fn check_weights(len: usize, weights: &[f64]) -> Result<(), Error> {
    if len == 0 {
        return Err(Error::EmptyBatch);
    }
    if weights.len() != len
        || !weights.iter().any(|&w| w > 0.)
        || weights
            .iter()
            .any(|&w| w < 0. || !(w as f32).is_finite() || (w > 0. && w as f32 == 0.))
    {
        return Err(Error::SampleWeight);
    }
    Ok(())
}

#[derive(Clone)]
pub(crate) struct Devices {
    primary: Device,
    others: Vec<Device>,
}

// Retained learner inputs keep exactly the partition used at upload.
// A replica change matters only when it affects at least one active row.
pub(crate) struct Partition<T> {
    pub rows: usize,
    parts: Vec<(Range<usize>, Device, T)>,
}

impl<T> Partition<T> {
    pub fn check(&self, devices: &Devices) -> Result<(), Error> {
        let layout = self
            .parts
            .iter()
            .map(|(range, device, _)| (range.clone(), device));
        if !devices.shards(self.rows)?.eq(layout) {
            return Err(Error::Dimensions);
        }
        Ok(())
    }

    pub fn batches(&self) -> impl ExactSizeIterator<Item = &T> {
        self.parts.iter().map(|(_, _, batch)| batch)
    }

    pub fn single(&self) -> Option<&T> {
        let [(_, _, batch)] = self.parts.as_slice() else {
            return None;
        };
        Some(batch)
    }
}

impl<T: Clone + Send> Partition<T> {
    // The caller checks both the active partition and the objective's
    // feature and output conventions before giving us retained tensors.
    pub fn step<M: Module>(
        &self,
        devices: &Devices,
        model: &mut M,
        optimizer: &mut ModuleOptimizer,
        rate: f64,
        loss: impl Fn(T, &M) -> Result<Tensor<1>, Error> + Copy + Send,
    ) -> Result<f32, Error> {
        let mut shards = self.batches();
        devices.optimize(model, optimizer, rate, self.rows, |_, _| {
            let data = shards.next().ok_or(Error::Dimensions)?.clone();
            Ok(move |model: &M| loss(data, model))
        })
    }
}

fn partial<M: Module>(
    model: &M,
    loss: Tensor<1>,
    weight: f32,
) -> Result<(Tensor<1>, GradientsParams), Error> {
    if !loss.is_tracked() {
        return Err(Error::NoGradient);
    }
    let weighted = if weight == 1.0 { loss } else { loss * weight };
    let gradients = GradientsParams::from_grads(weighted.backward(), model);
    // A gradient from a different shard would hide a disconnected loss
    // after reduction. Leave numerical checks on the reduced map.
    crate::_adam::require_model_gradient(&gradients)?;
    Ok((weighted.without_autodiff(), gradients))
}

impl Devices {
    pub fn new(primary: &Device) -> Self {
        Self {
            primary: primary.clone().without_autodiff(),
            others: Vec::new(),
        }
    }

    pub fn set_replicas(&mut self, extra: &[Device]) {
        self.others = extra
            .iter()
            .cloned()
            .map(Device::without_autodiff)
            .collect();
    }

    // The same partition governs both immediate updates and preloaded training batches.
    pub(crate) fn shards(
        &self,
        count: usize,
    ) -> Result<impl Iterator<Item = (Range<usize>, &Device)>, Error> {
        if count == 0 {
            return Err(Error::EmptyBatch);
        }
        let workers = count.min(1 + self.others.len());
        let width = count / workers;
        let remainder = count % workers;
        Ok(std::iter::once(&self.primary)
            .chain(&self.others)
            .take(workers)
            .enumerate()
            .map(move |(i, device)| {
                let start = i * width + remainder.min(i);
                let n = width + usize::from(i < remainder);
                (start..start + n, device)
            }))
    }

    pub fn prepare<T>(
        &self,
        rows: usize,
        mut build: impl FnMut(Range<usize>, &Device) -> Result<T, Error>,
    ) -> Result<Partition<T>, Error> {
        let parts = self
            .shards(rows)?
            .map(|(range, device)| {
                let batch = build(range.clone(), device)?;
                Ok((range, device.clone(), batch))
            })
            .collect::<Result<_, Error>>()?;
        Ok(Partition { rows, parts })
    }

    // The same transaction trains a classifier or a joint policy/value
    // network. Models with other state transitions (e.g. target updates)
    // stage those separately and use Pending for the common Adam step.
    pub fn fit<M: Module, T: Clone + Send>(
        &self,
        model: &mut M,
        optimizer: &mut ModuleOptimizer,
        rate: f64,
        batches: &[&Partition<T>],
        loss: impl Fn(T, &M) -> Result<Tensor<1>, Error> + Copy + Send,
    ) -> Result<Vec<f32>, Error> {
        if batches.is_empty() {
            return Err(Error::EmptyBatch);
        }
        let mut staged = model.clone();
        let mut adam = optimizer.clone();
        let reports = if batches.iter().all(|batch| batch.single().is_some()) {
            let mut pending = Pending::new(batches.len());
            for batch in batches {
                let data = batch.single().ok_or(Error::Dimensions)?;
                let value = loss(data.clone(), &staged)?;
                staged = pending.step(staged, &mut adam, rate, value)?;
            }
            pending.finish(&staged)?
        } else {
            batches
                .iter()
                .map(|batch| batch.step(self, &mut staged, &mut adam, rate, loss))
                .collect::<Result<_, _>>()?
        };
        *model = staged;
        *optimizer = adam;
        Ok(reports)
    }

    /// Encode on the caller so even non-Send states and encoders work. Only the resulting tensors and a fork of the model cross threads. Each job computes a mean over its own rows.
    pub fn optimize<M, Job>(
        &self,
        model: &mut M,
        optimizer: &mut ModuleOptimizer,
        rate: f64,
        count: usize,
        mut prepare: impl FnMut(Range<usize>, &Device) -> Result<Job, Error>,
    ) -> Result<f32, Error>
    where
        M: Module,
        Job: FnOnce(&M) -> Result<Tensor<1>, Error> + Send,
    {
        let mut shards = self.shards(count)?;
        let (range, primary) = shards.next().ok_or(Error::EmptyBatch)?;
        let first = range.len();
        let local = prepare(range, primary)?;
        let (loss, grads, mixed) = if first == count {
            crate::_adam::backward(model, local(model)?)?
        } else {
            let mut jobs = Vec::with_capacity(shards.size_hint().0);
            for (range, device) in shards {
                let n = range.len();
                let job = prepare(range, device)?;
                jobs.push((device, job, n as f32 / count as f32));
            }
            // A fork has fresh gradient history and preserves parameter IDs. The primary must not update until every shard has finished with the same weights.
            let (total, grads) = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(jobs.len());
                for (device, job, weight) in jobs {
                    let copy = model.clone();
                    handles.push(scope.spawn(move || {
                        let replica = copy.fork(&device.clone().autodiff());
                        partial(&replica, job(&replica)?, weight)
                    }));
                }
                let (mut total, local) =
                    partial(model, local(model)?, first as f32 / count as f32)?;
                let mut acc = GradientsAccumulator::new();
                acc.accumulate(model, local);
                for handle in handles {
                    let (loss, grads) = handle
                        .join()
                        .unwrap_or_else(|e| std::panic::resume_unwind(e))?;
                    total = total + loss.to_device(&self.primary);
                    acc.accumulate(model, grads.to_device(&self.primary, model));
                }
                Ok::<_, Error>((total, acc.grads()))
            })?;
            let (loss, mixed) = crate::_adam::checked_loss(model, &grads, total)?;
            (loss, grads, mixed)
        };
        let read_loss = || {
            let value = loss.try_into_scalar::<f32>().map_err(|_| Error::Output)?;
            value
                .is_finite()
                .then_some(value)
                .ok_or(Error::NonFiniteLoss)
        };
        let numerics = parameters::needs_check(rate, mixed);
        if !numerics && !parameters::asynchronous(primary) {
            let value = read_loss()?;
            *model = optimizer.step(rate, model.clone(), grads);
            return Ok(value);
        }
        let mut staged = optimizer.clone();
        let next = staged.step(rate, model.clone(), grads);
        // Order the loss read after the optimizer on asynchronous devices.
        // A successful read alone cannot validate the optimizer's outputs.
        let value = read_loss()?;
        parameters::verify(&next, numerics)?;
        *model = next;
        *optimizer = staged;
        Ok(value)
    }
}

// Keep only detached losses between steps. The learner stages a private
// model and optimizer until the final read validates every loss.
pub(crate) struct Pending {
    losses: crate::_adam::Losses,
    check_weights: bool,
    steps: usize,
}

impl Pending {
    pub fn new(steps: usize) -> Self {
        Self {
            losses: crate::_adam::Losses::new(steps),
            check_weights: false,
            steps,
        }
    }

    // The caller already staged a private model. Move it through the
    // optimizer so each step need not clone every parameter again.
    pub fn step<M: Module>(
        &mut self,
        model: M,
        optimizer: &mut ModuleOptimizer,
        rate: f64,
        loss: Tensor<1>,
    ) -> Result<M, Error> {
        let (grads, mixed) = self.losses.backward(&model, loss)?;
        self.check_weights |= parameters::needs_check(rate, mixed);
        Ok(optimizer.step(rate, model, grads))
    }

    #[cfg(feature = "profile-rolling")]
    pub(crate) fn scheduled<M: Module>(
        &mut self,
        model: M,
        optimizer: &mut ModuleOptimizer,
        rate: f64,
        loss: Tensor<1>,
        flow: &mut crate::_adam::rolling::Flow,
    ) -> Result<M, Error> {
        let (grads, report) = self.losses.scheduled(&model, loss)?;
        self.check_weights |= parameters::needs_check(rate, false);
        let next = optimizer.step(rate, model, grads);
        flow.commit(report)?;
        Ok(next)
    }

    // The staged model receives only additive Adam updates. A nonfinite
    // coordinate cannot become finite in a later step of this fit.
    pub fn finish(self, model: &impl Module) -> Result<Vec<f32>, Error> {
        let losses = self.losses.into_tensors();
        if self.check_weights
            || losses
                .first()
                .is_some_and(|x| parameters::asynchronous(&x.device()))
        {
            parameters::verify(model, self.check_weights)?;
        }
        let count = losses.len();
        let transaction = losses
            .into_iter()
            .fold(Transaction::default(), |tx, loss| tx.register(loss));
        let data = transaction.try_execute().map_err(|_| Error::Output)?;
        if data.len() != count {
            return Err(Error::Output);
        }
        let mut values = Vec::with_capacity(self.steps);
        for row in data {
            let row = row.convert::<f32>();
            let losses = row.as_slice::<f32>().map_err(|_| Error::Output)?;
            if !crate::_network::all_finite(losses) {
                return Err(Error::NonFiniteLoss);
            }
            values.extend_from_slice(losses);
        }
        if values.len() != self.steps {
            return Err(Error::Output);
        }
        Ok(values)
    }

    #[cfg(feature = "profile-graph")]
    pub(crate) fn into_vector(self, model: &impl Module) -> Result<Tensor<1>, Error> {
        let mut losses = self.losses.into_tensors();
        if losses.is_empty() || losses.iter().map(|x| x.dims()[0]).sum::<usize>() != self.steps {
            return Err(Error::Output);
        }
        let report = if losses.len() == 1 {
            losses.pop().ok_or(Error::Output)?
        } else {
            // Only the fallback needs slice assignments during capture.
            Tensor::cat(losses, 0)
        };
        Ok(if self.check_weights {
            parameters::checked_report(model, report)
        } else {
            report
        })
    }
}
