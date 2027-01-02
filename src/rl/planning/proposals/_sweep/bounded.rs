//! Certify an action from a subset of scheduled draws.

use super::{Error, Proposal, Readout, Rng, SampledPlanner, Step, sampled};
use crate::{alloc::Passes, root::BoundedReturns};

struct Evidence<F, C> {
    candidates: Vec<C>,
    limits: F,
    width: usize,
    passes: Passes,
    bounds: Vec<BoundedReturns<'static>>,
    active: Vec<bool>,
}

impl<S, D, M, F> Readout<S, D, M> for Evidence<F, M::Candidate>
where
    M: Proposal<S>,
    F: FnMut(&S, &M::Action) -> (f64, f64),
{
    fn open(
        &mut self,
        state: &S,
        action: &M::Action,
        candidate: M::Candidate,
        slot: u32,
    ) -> Result<(), Error<D, M::Error>> {
        let limits = (self.limits)(state, action);
        let visits = u64::from(self.passes.visits(slot));
        self.bounds
            .push(BoundedReturns::uniform(visits, limits).map_err(Error::Target)?);
        self.candidates.push(candidate);
        Ok(())
    }

    fn observe(
        &mut self,
        row: usize,
        slot: usize,
        value: f64,
        _: bool,
    ) -> Result<(), Error<D, M::Error>> {
        self.bounds
            .get_mut(row * self.width + slot)
            .ok_or(sampled::Error::InconsistentInformation)?
            .observe(value)
            .map_err(Error::Target)
    }

    fn next_round(&mut self, _: u32, width: u32) -> u32 {
        let mut more = false;
        for (row, active) in self
            .bounds
            .chunks_exact(self.width)
            .zip(self.active.chunks_exact_mut(self.width))
        {
            active.fill(false);
            let mut slots = BoundedReturns::contenders(row);
            if let (Some(first), Some(second)) = (slots.next(), slots.next()) {
                more = true;
                for i in [first, second].into_iter().chain(slots) {
                    if let Some(flag) = active.get_mut(i) {
                        *flag = true;
                    }
                }
            }
        }
        if more { width } else { 0 }
    }

    fn scheduled(
        &self,
        row: usize,
        slot: usize,
    ) -> Result<(usize, Option<M::Candidate>), sampled::Error> {
        let i = row * self.width + slot;
        let (&active, &candidate) = self
            .active
            .get(i)
            .zip(self.candidates.get(i))
            .ok_or(sampled::Error::InconsistentInformation)?;
        Ok((slot, active.then_some(candidate)))
    }
}

impl<T, M> SampledPlanner<T, M> {
    /// Return the physical actions with the highest final mean, omitting visits that cannot affect the fixed-budget winner.
    ///
    /// Matches [`sampled::Outcome::best_mean_slot`] after [`Self::search`]. When the last round is complete this also matches [`Self::recommend`]. In a partial round, earlier slots get another observation but no automatic advantage in the comparison.
    ///
    /// Supply **hard inclusive limits** on each simulated return, including the discounted bootstrap. The callback runs once per slot. The first round draws and evaluates all slots. After each round, only slots that can still win under [`BoundedReturns::contenders`] receive more visits.
    /// Equal final means favor the earlier slot, even for duplicate actions.
    ///
    /// Agreement requires the same independence conditions as [`Self::recommend`], including predictions unchanged by batch composition. Limits must hold even for skipped draws, which cannot be checked. Bound the actual floating-point backup, including rounding and the trace mix. A narrow interval estimated from data does not provide this guarantee. Use [`Self::search`] for labels, and prefer [`Self::recommend`] when simulations are cheap.
    ///
    /// # Errors
    ///
    /// Requires a fixed sweep schedule and a fresh transition on each visit, as in [`Self::repeated_sweep`]. Rejects invalid limits, observed returns outside them, and errors encountered in the work performed.
    ///
    /// ```
    /// use arbolearn::rl::{Step, planning::{Generator, SampledPlanner}};
    /// use arbolearn::rng::Rng;
    /// use arbolearn::sampled::{RootSchedule, Scenarios};
    /// let model = Generator::new(|_: &(), rng| rng.open01(), |_| 0.);
    /// let step = |_: &(), a: &f64, rng: &mut Rng| {
    ///     Ok::<_, ()>(Step::terminal((), a + rng.open01()))
    /// };
    /// let schedule = RootSchedule { initial_rounds: 8, scenarios: Scenarios::Shared };
    /// let mut planner = SampledPlanner::repeated_sweep(step, model, 12, schedule)?;
    /// let roots = [(5, &()), (9, &())];
    /// let action = planner.recommend_bounded(&roots, |_, &a| (a, a + 1.))?;
    /// assert_eq!(action, planner.recommend(&roots)?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn recommend_bounded<S, D>(
        &mut self,
        roots: &[(u64, &S)],
        mut limits: impl FnMut(&S, &M::Action) -> (f64, f64),
    ) -> Result<Vec<M::Action>, Error<D, M::Error>>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        if roots.is_empty() {
            return Ok(Vec::new());
        }
        let budget = self.config.simulations;
        let width = self
            .config
            .prepare(None)?
            .sweep_width()
            .ok_or(sampled::Error::InvalidConfig)?;
        let trace = self.trace()?;
        let mut choices = Vec::with_capacity(roots.len());
        for group in roots.chunks(self.limit()) {
            let outputs = self.root_predictions(group)?;
            let mut evidence = Evidence {
                candidates: Vec::new(),
                limits: &mut limits,
                width: width as usize,
                passes: Passes::new(budget, width),
                bounds: Vec::new(),
                active: Vec::new(),
            };
            let count = group
                .len()
                .checked_mul(evidence.width)
                .ok_or(sampled::Error::InvalidConfig)?;
            evidence
                .bounds
                .try_reserve_exact(count)
                .map_err(|_| sampled::Error::InvalidConfig)?;
            evidence
                .candidates
                .try_reserve_exact(count)
                .map_err(|_| sampled::Error::InvalidConfig)?;
            evidence.active.resize(count, false);
            let mut batch = self.frontier(group, width, trace, evidence);
            self.run_sweep(group, outputs, width, &mut batch)?;
            let evidence = batch.readout;
            for (row, bounds) in evidence
                .candidates
                .chunks_exact(evidence.width)
                .zip(evidence.bounds.chunks_exact(evidence.width))
            {
                let &winner = BoundedReturns::settled_slot(bounds)
                    .and_then(|i| row.get(i))
                    .ok_or(sampled::Error::InconsistentInformation)?;
                choices.push(self.model.action(winner));
            }
        }
        Ok(choices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::planning::{
        Generator,
        proposals::_tests::{Guided, dynamics},
    };
    use crate::root;
    use sampled::{RootSchedule, Scenarios, Widening};
    use std::cell::Cell;

    #[test]
    fn mixed_backups_keep_the_winner_in_the_original_streams() {
        let roots = [(7, &1), (32, &4), (8, &0), (8, &2), (21, &5), (37, &3)];
        for scenarios in [Scenarios::Sequential, Scenarios::Shared, Scenarios::BySlot] {
            let schedule = RootSchedule {
                initial_rounds: 8,
                scenarios,
            };
            for limit in [1, 4, 128] {
                let mut planner =
                    SampledPlanner::repeated_sweep(dynamics, Guided::default(), 12, schedule)
                        .unwrap()
                        .with_batch_limit(limit);
                planner.lambda = 0.5;
                planner.gamma = 0.5;
                let full = planner.recommend(&roots).unwrap();
                planner.model.batches.clear();
                let mut calls = 0;
                let choices = planner
                    .recommend_bounded(&roots, |&s, &a| {
                        calls += 1;
                        match s {
                            0 | 2 => (a, a),
                            1 => (a - 3.25, a - 3.25),
                            _ => (a, a + 1. + 0.5 * f64::from(s - 1)),
                        }
                    })
                    .unwrap();
                assert_eq!(choices, full);
                assert_eq!(calls, roots.len() * 12);
                assert!(planner.model.batches.iter().all(|b| b.len() <= limit));
                assert_eq!(
                    planner
                        .model
                        .batches
                        .iter()
                        .flatten()
                        .filter(|s| **s == -13)
                        .count(),
                    12
                );
            }
        }
    }

    #[test]
    fn partial_sweeps_keep_shorter_contenders_and_the_original_streams() {
        let roots: Vec<_> = (1..=19)
            .flat_map(|seed| [(seed, &3), (seed, &4), (seed, &5)])
            .collect();
        for scenarios in [Scenarios::Sequential, Scenarios::Shared, Scenarios::BySlot] {
            let schedule = RootSchedule {
                initial_rounds: 5,
                scenarios,
            };
            for limit in [1, 4, 128] {
                let mut planner =
                    SampledPlanner::repeated_sweep(dynamics, Guided::default(), 4, schedule)
                        .unwrap()
                        .with_batch_limit(limit);
                planner.gamma = 0.5;
                let mut winners = [false; 2];
                for budget in 5..=19 {
                    planner.config.simulations = budget;
                    let full = planner.search(&roots).unwrap();
                    let choices = planner
                        .recommend_bounded(&roots, |&s, &a| {
                            let low = a + 0.5 * f64::from(s - 1);
                            (low - 1e-12, low + 1. + 1e-12)
                        })
                        .unwrap();
                    assert_eq!(choices.len(), roots.len());
                    for (choice, result) in choices.into_iter().zip(full) {
                        let slot = result.best_mean_slot().unwrap();
                        if !budget.is_multiple_of(4) {
                            winners[usize::from((slot as u32) < budget % 4)] = true;
                        }
                        assert_eq!(choice, planner.model.action(result.policy[slot].action));
                    }
                }
                assert_eq!(winners, [true, true]);
            }
        }
    }

    #[test]
    fn duplicate_actions_need_only_one_round_for_known_ties() {
        let calls = Cell::new(0);
        let step = |_: &(), _: &bool, _: &mut Rng| {
            calls.set(calls.get() + 1);
            Ok::<_, ()>(Step::terminal((), 0.))
        };
        let model = Generator::new(|_: &(), r| r.open01() > 0.5, |_| 0.);
        let schedule = RootSchedule {
            initial_rounds: 20,
            scenarios: Scenarios::Sequential,
        };
        let mut planner = SampledPlanner::repeated_sweep(step, model, 5, schedule).unwrap();
        let roots = [(27, &()), (31, &())];
        let action = planner.recommend_bounded(&roots, |_, _| (0., 0.)).unwrap();
        assert_eq!(calls.get(), 10);
        assert_eq!(action, planner.recommend(&roots).unwrap());
        assert_eq!(calls.get(), 210);
        planner.config.simulations = 99;
        assert_eq!(
            planner.recommend_bounded(&roots, |_, _| (0., 0.)).unwrap(),
            action
        );
        assert_eq!(calls.get(), 220);
    }

    #[test]
    fn invalid_schedule_or_observed_limits_are_errors() {
        let schedule = RootSchedule {
            initial_rounds: 3,
            scenarios: Scenarios::Shared,
        };
        let mut planner =
            SampledPlanner::repeated_sweep(dynamics, Guided::default(), 4, schedule).unwrap();
        let config = planner.config;
        let roots = [(51, &1)];
        for (budget, outcomes) in [
            (11, Widening::ONE),
            (16, Widening::Always),
            (12, Widening::ONE),
        ] {
            planner.config.simulations = budget;
            planner.config.outcomes = outcomes;
            assert!(matches!(
                planner.recommend_bounded(&roots, |_, _| (0., 1.)),
                Err(Error::Search(sampled::Error::InvalidConfig))
            ));
        }
        assert!(planner.model.batches.is_empty());
        planner.config = config;
        // This bounds the immediate reward but misses the truncated bootstrap.
        assert!(matches!(
            planner.recommend_bounded(&roots, |_, _| (1., 2.)),
            Err(Error::Target(root::Error::InvalidRule))
        ));
        assert!(matches!(
            planner.recommend_bounded(&roots, |_, _| (0., f64::NAN)),
            Err(Error::Target(root::Error::NonFinite))
        ));
        assert!(matches!(
            planner.recommend_bounded(&[(1, &9)], |_, _| (-1., 1.)),
            Err(Error::Dynamics("simulation"))
        ));
    }
}
