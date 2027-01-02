//! Continue a sequence using the same private slots and deferred loss
//! checks as a fresh fit. Never expose a view of a recorded state.
use super::{
    super::{Batches, Group, Groups, banks, control_row, controls, raw},
    Labelled,
};
use crate::{
    _adam::{
        bridge::{Bank, Template},
        parameters,
    },
    _capture::gradient::{PendingRoots, local_training},
    _network::check_rate,
    Error, Mlp, Network, PolicyValue, planning, supervised,
    supervised::Supervised,
};
use burn::optim::ModuleOptimizer;

/// Reuse one CUDA graph for consecutive updates of a trained learner.
///
/// Available with `profile-rolling` on eager CUDA. Create a session with
/// [`Supervised::cuda_window`] or [`PolicyValue::cuda_window`]. Each successful
/// [`update`](Self::update) publishes one complete model and optimizer state.
/// Dropping the session releases the recording and leaves the learner ready
/// for ordinary updates. Use [`crate::CudaUpdate`] for changing input data.
///
/// The session keeps the input batches on the device. It needs exclusive
/// access to the learner and must stay on its original thread and stream.
/// Keep native distributed synchronization off throughout its lifetime.
/// Recording and importing the existing Adam history have a startup cost,
/// including one host read of the moments.
///
/// ```no_run
/// use arbolearn_burn::{Error, Mlp, supervised::{PreparedBatch, Supervised}};
///
/// fn fit(learner: &mut Supervised<Mlp>, data: &[PreparedBatch; 5]) -> Result<(), Error> {
///     let before = learner.update_prepared(&data[0])?;
///     assert!(before.is_finite());
///     let mut session = learner.cuda_window(&data[1..], 2)?;
///     // Batches 3 and 4, then 1 and 2. Read all four losses together.
///     let losses = session.update(&[1, 0], &[0.001; 4])?;
///     assert_eq!(losses.len(), 4);
///     let _frozen = session.learner().predictor();
///     Ok(())
/// }
/// ```
pub struct CudaWindow<'a, L> {
    learner: &'a mut L,
    // A sealed adapter provides the only access to this pair. Keep its
    // private trait and its batch layout out of the public interface.
    state: fn(&mut L) -> (&mut Mlp, &mut ModuleOptimizer),
    plans: Groups<Mlp, ()>,
    template: Template,
    bank: Bank,
    pending: PendingRoots,
}

impl Supervised<Mlp> {
    /// Record equal groups of prepared batches for a [`CudaWindow`].
    /// Take at least one ordinary Adam step before recording. `width` counts
    /// updates per replay and must divide the number of batches.
    ///
    /// # Errors
    ///
    /// Rejects empty or incompatible groups, nonlocal training, transformed
    /// or frozen parameters, clipping, and incomplete or inconsistent Adam state.
    pub fn cuda_window(
        &mut self,
        data: &[supervised::PreparedBatch],
        width: usize,
    ) -> Result<CudaWindow<'_, Self>, Error> {
        CudaWindow::record(self, data, width)
    }
}

impl<C> PolicyValue<Mlp, C> {
    /// Record masked policy and value targets for a [`CudaWindow`].
    /// As in [`Supervised::cuda_window`], one replay consumes `width` updates.
    /// Keep row counts, masks' dimensions, and auxiliary loss weights fixed.
    ///
    /// # Errors
    ///
    /// Requires an existing local Adam history and compatible single-device
    /// batches. Rejects invalid widths, clipping, or unsupported parameters.
    pub fn cuda_window(
        &mut self,
        data: &[planning::PreparedBatch],
        width: usize,
    ) -> Result<CudaWindow<'_, Self>, Error> {
        CudaWindow::record(self, data, width)
    }
}

impl<'a, L> CudaWindow<'a, L> {
    fn record(learner: &'a mut L, data: &[L::Batch], width: usize) -> Result<Self, Error>
    where
        L: Labelled<Model = Mlp>,
    {
        Batches::check(data.len(), width)?;
        local_training()?;
        let device = learner.device().clone();
        if !crate::_cube::eager_cuda(&device) {
            return Err(Error::Cuda("recording an Adam window without eager CUDA"));
        }
        let (model, optimizer) = learner.state();
        if optimizer.has_gradient_clipping() {
            return Err(Error::Dimensions);
        }
        let (template, bank) = Template::adopt(model, &device, optimizer.to_record())?;
        let plans = Groups::labelled_with(learner, data, width, true)?;
        Ok(Self {
            learner,
            state: L::state,
            plans,
            template,
            bank,
            pending: PendingRoots::default(),
        })
    }

    /// Inspect or checkpoint the last committed learner.
    #[must_use]
    pub fn learner(&self) -> &L {
        self.learner
    }

    /// Number of completed Adam updates, including steps before recording.
    #[must_use]
    pub fn step(&self) -> usize {
        self.bank.clock
    }

    /// Apply the selected groups in order and return all pre-update losses.
    /// Group numbers start at zero. Reordering and repetition are valid.
    /// The maximum number of groups in one call is the number recorded.
    /// Supply one learning rate per update, in playback order.
    ///
    /// # Errors
    ///
    /// Rejects empty or oversized requests, bad indices or rates, a changed
    /// stream or unsupported synchronization. A nonfinite loss or gradient
    /// can surface after later groups execute. On any error the learner and
    /// its clock stay at the last complete update window.
    pub fn update(&mut self, groups: &[usize], rates: &[f64]) -> Result<Vec<f32>, Error> {
        self.apply(groups, rates, usize::MAX)
    }

    #[cfg(test)]
    pub(crate) fn fail_during_install(
        &mut self,
        groups: &[usize],
        rates: &[f64],
        parameter: usize,
    ) -> Result<Vec<f32>, Error> {
        self.apply(groups, rates, parameter)
    }

    fn apply(
        &mut self,
        groups: &[usize],
        rates: &[f64],
        fail_after: usize,
    ) -> Result<Vec<f32>, Error> {
        let (model, optimizer) = (self.state)(self.learner);
        let mut next = self.bank.clone();
        let (updated_model, losses) =
            self.plans
                .window(model, &mut next, groups, rates, &mut self.pending)?;
        if losses.len() != rates.len()
            || self.bank.clock.checked_add(rates.len()) != Some(next.clock)
        {
            return Err(Error::Output);
        }
        let updated = self.template.bind(&updated_model, &next, fail_after)?;
        *model = updated_model;
        *optimizer = updated;
        self.bank = next;
        Ok(losses)
    }
}

impl Groups<Mlp, ()> {
    /// Import and export once across several replays. Caller discards the
    /// candidate bank on any error and validates the clock before binding.
    fn window(
        &mut self,
        model: &Mlp,
        optimizer: &mut Bank,
        order: &[usize],
        rates: &[f64],
        pending: &mut PendingRoots,
    ) -> Result<(Mlp, Vec<f32>), Error> {
        self.run.check_stream()?;
        if self.frozen.is_some()
            || self.run.output.0.layout() != model.layout()
            || order.is_empty()
            || order.len() > self.groups.len()
            || self.width.checked_mul(order.len()) != Some(rates.len())
        {
            return Err(Error::Dimensions);
        }
        let (initial, first) = banks::state::import(model, optimizer)?;
        let last = first
            .checked_add(rates.len())
            .ok_or(Error::InvalidInterval)?;
        let mut tick = first;
        let mut groups = Vec::with_capacity(order.len());
        for (&index, rates) in order.iter().zip(rates.chunks_exact(self.width)) {
            let batch = self.groups.get(index).ok_or(Error::Dimensions)?;
            let mut schedule = Vec::with_capacity(4 * self.width);
            for &rate in rates {
                check_rate(rate)?;
                if parameters::needs_check(rate, false) {
                    return Err(Error::Dimensions);
                }
                tick += 1;
                schedule.extend(control_row(tick, rate, false)?);
            }
            groups.push(Group {
                inputs: batch.inputs.clone(),
                schedule: controls(schedule, self.width, &self.run.device)?,
                reports: batch.reports.clone(),
            });
        }

        self.complete = false;
        // Retain root accounting on failure. Only the exported parameters
        // become trainable Burn roots, independent of the number of replays.
        let written = self.run.output.1.as_flattened();
        let result = self.deferred(&initial, &groups, || {
            let mut values = banks::copies(written)?;
            if let Some(seed) = pending.account(initial.len(), &self.run.output.2)? {
                values.push(raw(&seed).ok_or(Error::Output)?);
            }
            Ok(values)
        });
        let (losses, mut copies) = result?;
        // The optional cleanup seed requires the same stream barrier but
        // has no entry in the optimizer.
        copies.truncate(written.len());
        let (slots, rest) = copies.as_chunks::<3>();
        if !rest.is_empty() || slots.len() != initial.len() {
            return Err(Error::Dimensions);
        }
        let model = banks::state::publish(model, optimizer, slots.to_vec(), last)?;
        Ok((model, losses))
    }
}
