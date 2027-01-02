//! Test-only handoff between ordinary training and a captured group.
//! One mutable borrow keeps the optimizer, parameters, and bank in lockstep.
use super::{Groups, Labelled};
use crate::{
    _adam::bridge::{Bank, Template},
    Error,
};
use std::time::{Duration, Instant};

pub(crate) struct Session<'a, A: Labelled> {
    learner: &'a mut A,
    plans: Groups<A::Model, ()>,
    template: Template,
    bank: Bank,
    pub(crate) adoption: Duration,
    pub(crate) publication: Duration,
}

impl<'a, A: Labelled<Model: Sync>> Session<'a, A> {
    pub(crate) fn new(learner: &'a mut A, data: &[A::Batch], width: usize) -> Result<Self, Error> {
        super::Batches::check(data.len(), width)?;
        // The bridge needs a trained optimizer. Adoption keeps the original intact.
        let start = Instant::now();
        let device = learner.device().clone();
        let (model, optimizer) = learner.state();
        if optimizer.has_gradient_clipping() {
            return Err(Error::Dimensions);
        }
        let (template, bank) = Template::adopt(model, &device, optimizer.to_record())?;
        let adoption = start.elapsed();
        let plans = Groups::labelled_with(learner, data, width, true)?;
        Ok(Self {
            learner,
            plans,
            template,
            bank,
            adoption,
            publication: Duration::ZERO,
        })
    }

    pub(crate) fn learner(&self) -> &A {
        self.learner
    }

    pub(crate) fn clock(&self) -> usize {
        self.bank.clock
    }

    pub(crate) fn advance(&mut self, group: usize, rates: &[f64]) -> Result<Vec<f32>, Error> {
        self.transaction(&[group], rates)
    }

    /// Each group still checks the losses and copies the recorded output.
    /// Publish the new optimizer only after all groups have succeeded.
    pub(crate) fn transaction(
        &mut self,
        groups: &[usize],
        rates: &[f64],
    ) -> Result<Vec<f32>, Error> {
        self.try_transaction(groups, rates, usize::MAX)
    }

    /// Interrupt publication after a specified parameter for fault injection.
    pub(crate) fn try_transaction(
        &mut self,
        groups: &[usize],
        rates: &[f64],
        fail_after: usize,
    ) -> Result<Vec<f32>, Error> {
        self.apply(groups, rates, fail_after, false)
    }

    /// Share one completion point across a bounded sequence of groups.
    pub(crate) fn window(&mut self, groups: &[usize], rates: &[f64]) -> Result<Vec<f32>, Error> {
        self.apply(groups, rates, usize::MAX, true)
    }

    fn apply(
        &mut self,
        groups: &[usize],
        rates: &[f64],
        fail_after: usize,
        defer: bool,
    ) -> Result<Vec<f32>, Error> {
        let width = self.plans.width;
        if groups.is_empty() || groups.len().checked_mul(width) != Some(rates.len()) {
            return Err(Error::Dimensions);
        }
        let last = self
            .clock()
            .checked_add(rates.len())
            .ok_or(Error::InvalidInterval)?;
        let mut next = self.bank.clone();
        let (model, optimizer) = self.learner.state();
        let (updated_model, losses) = if defer {
            self.plans.window(model, &mut next, groups, rates)?
        } else {
            let mut candidate = None;
            let mut losses = Vec::with_capacity(rates.len());
            let mut steps = Vec::with_capacity(width);
            for (&group, rates) in groups.iter().zip(rates.chunks_exact(width)) {
                steps.clear();
                steps.extend(rates.iter().map(|&rate| (rate, false)));
                let result = self.plans.advance(
                    candidate.as_ref().unwrap_or(model),
                    None,
                    &mut next,
                    group,
                    &steps,
                )?;
                if result.target.is_some() || result.losses.len() != width {
                    return Err(Error::Output);
                }
                losses.extend(result.losses);
                candidate = Some(result.model);
            }
            (candidate.ok_or(Error::EmptyBatch)?, losses)
        };
        if next.clock != last || losses.len() != rates.len() {
            return Err(Error::Output);
        }
        // Bind independent copies of the graph outputs. Complete every fallible step before the three writes.
        let start = Instant::now();
        let (updated, watch) = self.template.bind(&updated_model, &next, fail_after)?;
        drop(watch);
        *model = updated_model;
        *optimizer = updated;
        self.bank = next;
        self.publication += start.elapsed();
        Ok(losses)
    }
}
