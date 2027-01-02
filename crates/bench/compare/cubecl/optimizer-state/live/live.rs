//! A single group on an existing learner. All externally visible buffers are owned copies.
use super::{Groups, Snapshot, banks, controls, finish_vector, raw};
use crate::{
    _adam::{correction, parameters},
    _network::check_rate,
    Error,
};
use burn::optim::ModuleOptimizer;

pub(crate) struct Published<M> {
    pub(crate) model: M,
    pub(crate) target: Option<M>,
    pub(crate) losses: Vec<f32>,
}

impl<M: Snapshot + Sync, T: Copy> Groups<M, T> {
    /// All supplied tensors belong to the same staged learner. Discard the entire stage on error.
    pub(crate) fn advance(
        &mut self,
        model: &M,
        target: Option<&M>,
        optimizer: &mut ModuleOptimizer,
        group: usize,
        steps: &[(f64, bool)],
    ) -> Result<Published<M>, Error> {
        self.run.check_stream()?;
        let layout = self.run.output.0.layout();
        if model.layout() != layout
            || target.is_some_and(|m| m.layout() != layout)
            || target.is_some() != self.frozen.is_some()
            || steps.len() != self.width
        {
            return Err(Error::Dimensions);
        }
        let batches = self.groups.get(group).ok_or(Error::Dimensions)?;
        let (state, time) = banks::state::import(model, optimizer)?;
        let last = time
            .checked_add(steps.len())
            .ok_or(Error::InvalidInterval)?;
        if state.len() != self.entry.len() {
            return Err(Error::Dimensions);
        }
        let mut schedule = Vec::with_capacity(4 * self.width);
        for ((rate, sync), step) in steps.iter().copied().zip(time + 1..=last) {
            check_rate(rate)?;
            // The capture may omit the optional parameter pass. Handle such rates through ordinary training.
            if parameters::needs_check(rate, false) || (sync && target.is_none()) {
                return Err(Error::Dimensions);
            }
            let (bias, eps) = correction(step)?;
            schedule.extend([rate as f32, bias, eps, if sync { 1. } else { 0. }]);
        }
        let mut refresh = batches.stage_from(
            &self.schedule,
            &self.inputs,
            controls(schedule, self.width, &self.run.device)?,
        )?;
        for (dst, src) in self.entry.as_flattened().iter().zip(state.as_flattened()) {
            refresh.push(dst, src.clone())?;
        }
        let frozen = self.frozen.as_deref().unwrap_or_default();
        if let Some(source) = target {
            let old_target = banks::read_target(source)?;
            if old_target.len() != frozen.len() {
                return Err(Error::Dimensions);
            }
            for (dst, src) in frozen.iter().zip(old_target) {
                refresh.push(dst, src)?;
            }
        }

        // Never publish aliases into the next invocation. Order the exports after the graph and before the finite-loss barrier.
        let pending = &mut self.pending_roots;
        self.complete = false;
        // SAFETY: only private slots are refreshed. All sources are retained by Inputs through submission, on this stream. The projection, optimizer and frozen model stay private, including on failure. The successful loss read and SyncOnFailure cover the copies.
        let (mut copies, losses) = unsafe {
            self.run.read_refreshed(refresh, |(_, outputs, report)| {
                if outputs.len() != state.len() {
                    return Err(Error::Dimensions);
                }
                let count = outputs.len();
                let written = outputs
                    .as_flattened()
                    .iter()
                    .chain(frozen)
                    .cloned()
                    .collect::<Vec<_>>();
                let copies = banks::copies(&written)?;
                let seed = pending
                    .account(count, report)?
                    .map(|s| raw(&s).ok_or(Error::Output))
                    .transpose()?;
                let losses = finish_vector(
                    report,
                    self.width,
                    written.iter().chain(&copies).chain(&seed),
                )?;
                Ok((copies, losses))
            })?
        };
        // A target synchronization takes its IDs from the online module. The recorded target supplies the actual values, even if the last synchronization preceded the final step.
        let target = target
            .map(|m| {
                let values = copies.split_off(state.as_flattened().len());
                if steps.iter().any(|&(_, sync)| sync) {
                    banks::restore_target(&model.valid(), values)
                } else {
                    banks::restore_target(m, values)
                }
            })
            .transpose()?;
        let (state, rest) = copies.as_chunks::<3>();
        if !rest.is_empty() {
            return Err(Error::Dimensions);
        }
        let state = state.to_vec();
        let model = banks::state::publish(model, optimizer, state, last)?;
        Ok(Published {
            model,
            target,
            losses,
        })
    }
}
