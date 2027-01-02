//! Full search statistics, including adaptive allocation and teaching labels.

use super::{Error, Outcome, Proposal, Readout, sampled};

pub(super) struct Outcomes<'a, C> {
    plans: &'a mut [sampled::Halving],
    results: Vec<Outcome<C>>,
    sums: sampled::RoundSums,
    completed: u32,
    budget: u32,
    width: u32,
    extra: u32,
    regular: f64,
    extended: f64,
}

impl<'a, C> Outcomes<'a, C> {
    pub(super) fn new(
        plans: &'a mut [sampled::Halving],
        roots: usize,
        budget: u32,
        width: u32,
    ) -> Self {
        let passes = crate::alloc::Passes::new(budget, width);
        // Convert before adding one so even a single slot with u32::MAX visits fits.
        let complete = f64::from(passes.full);
        let total = f64::from(budget);
        Self {
            plans,
            results: Vec::with_capacity(roots),
            sums: sampled::RoundSums::default(),
            completed: 0,
            budget,
            width,
            extra: passes.extra,
            regular: complete / total,
            extended: (complete + 1.) / total,
        }
    }
}

impl<S, D, M: Proposal<S>> Readout<S, D, M> for Outcomes<'_, M::Candidate> {
    fn begin_root(&mut self) -> Result<(), sampled::Error> {
        let mut policy = Vec::new();
        policy
            .try_reserve_exact(self.width as usize)
            .map_err(|_| sampled::Error::InvalidConfig)?;
        self.results.push(Outcome {
            policy,
            information_sets: 1,
            edges: self.width as usize,
        });
        Ok(())
    }

    fn open(
        &mut self,
        _: &S,
        _: &M::Action,
        candidate: M::Candidate,
        slot: u32,
    ) -> Result<(), Error<D, M::Error>> {
        self.results
            .last_mut()
            .ok_or(sampled::Error::InvalidRoot)?
            .policy
            .push(sampled::Move {
                action: candidate,
                visits: 0,
                mean: 0.,
                probability: if slot < self.extra {
                    self.extended
                } else {
                    self.regular
                },
            });
        Ok(())
    }

    #[inline(always)]
    fn observe(
        &mut self,
        row: usize,
        slot: usize,
        value: f64,
        expanded: bool,
    ) -> Result<(), Error<D, M::Error>> {
        let root = self
            .results
            .get_mut(row)
            .ok_or(sampled::Error::InvalidRoot)?;
        root.information_sets += usize::from(expanded);
        let arm = root
            .policy
            .get_mut(slot)
            .ok_or(sampled::Error::InconsistentInformation)?;
        let cache = if let Some(plan) = self.plans.get_mut(row) {
            plan.observe(slot, arm.visits, arm.mean, value);
            plan.cache_means(self.completed)
        } else {
            // In cyclic order the final width visits touch every slot once, even across a partial last pass. Publish each mean on that visit.
            self.completed + slot as u32 >= self.budget - self.width
        };
        self.sums.observe(
            row * self.width as usize + slot,
            &mut arm.visits,
            &mut arm.mean,
            value,
            cache,
        );
        Ok(())
    }

    fn next_round(&mut self, completed: u32, mut slots: u32) -> u32 {
        self.completed = completed;
        // The phase width is common to every root. Only order and membership vary. Every pending backup has already arrived.
        for (plan, root) in self.plans.iter_mut().zip(&self.results) {
            let active = plan.round(completed, |i| root.policy.get(i).map_or(0., |m| m.mean));
            slots = slots.min(active as u32);
        }
        slots
    }

    #[inline]
    fn scheduled(
        &self,
        row: usize,
        i: usize,
    ) -> Result<(usize, Option<M::Candidate>), sampled::Error> {
        let slot = match self.plans.get(row) {
            Some(plan) => plan.index(i)?,
            None => i,
        };
        let arm = self
            .results
            .get(row)
            .and_then(|o| o.policy.get(slot))
            .ok_or(sampled::Error::InconsistentInformation)?;
        Ok((slot, Some(arm.action)))
    }
}

impl<C> Outcomes<'_, C> {
    pub(super) fn finish(mut self) -> Vec<Outcome<C>> {
        if self.budget != self.width && !self.plans.is_empty() {
            for (row, result) in self.results.iter_mut().enumerate() {
                for (slot, m) in result.policy.iter_mut().enumerate() {
                    if !self.sums.is_empty() && m.visits > 1 {
                        m.mean = self
                            .sums
                            .read(row * self.width as usize + slot, m.visits, m.mean);
                    }
                    m.probability = f64::from(m.visits) / f64::from(self.budget);
                }
            }
        }
        self.results
    }
}
