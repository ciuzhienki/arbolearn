//! A pass over the frontier per round when every root transition is fresh.

use super::{
    Error, Lambda, Outcome, Prediction, Proposal, Rng, SampledPlanner, SearchResult, Step,
    check_step, predict, predicted_edge, sampled,
};

mod bounded;
mod outcomes;
use outcomes::Outcomes;

// Both readouts consume the same proposals and backups. Only a full sweep builds an Outcome. A skipped slot still has a stream position.
trait Readout<S, D, M: Proposal<S>> {
    fn begin_root(&mut self) -> Result<(), sampled::Error> {
        Ok(())
    }
    fn open(
        &mut self,
        state: &S,
        action: &M::Action,
        candidate: M::Candidate,
        slot: u32,
    ) -> Result<(), Error<D, M::Error>>;
    fn observe(
        &mut self,
        row: usize,
        slot: usize,
        value: f64,
        expanded: bool,
    ) -> Result<(), Error<D, M::Error>>;
    fn next_round(&mut self, completed: u32, slots: u32) -> u32;
    fn scheduled(
        &self,
        row: usize,
        i: usize,
    ) -> Result<(usize, Option<M::Candidate>), sampled::Error>;
}

struct Frontier<S, P, R> {
    readout: R,
    live: Vec<(usize, usize, Step<S>)>,
    predictions: Vec<Prediction<P>>,
    trace: Lambda,
    limit: usize,
}

impl<T, M> SampledPlanner<T, M> {
    /// Draw a fixed set of proposals, visit each once per round, and play and teach a greedy choice by mean return with uniform ties. Model calls span roots and slots up to the batch limit. The automatic visit targets of a regular tree are uniform after complete rounds.
    ///
    /// # Errors
    ///
    /// Rejects zero slots, zero rounds, or a total budget that exceeds `u32`.
    ///
    /// ```
    /// use arbolearn::rl::{Policy, Step, planning::{Generator, SampledPlanner}};
    /// use arbolearn::sampled::{RootSchedule, Scenarios};
    /// use arbolearn::rng::Rng;
    /// let model = Generator::new(|_: &(), rng| rng.open01(), |_| 0.);
    /// let step = |_: &(), a: &f64, rng: &mut Rng| {
    ///     Ok::<_, ()>(Step::terminal((), a + rng.open01()))
    /// };
    /// let schedule = RootSchedule { initial_rounds: 4, scenarios: Scenarios::Shared };
    /// let mut actor = SampledPlanner::repeated_sweep(step, model, 12, schedule)?;
    /// let choice = actor.act(&(), &mut Rng::new(21))?;
    /// assert!(choice.info.policy.iter().all(|(a, _)| *a <= choice.action));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn repeated_sweep<S, D>(
        step: T,
        model: M,
        slots: u32,
        schedule: sampled::RootSchedule,
    ) -> Result<Self, sampled::Error>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        let width = std::num::NonZeroU32::new(slots).ok_or(sampled::Error::InvalidConfig)?;
        let budget = slots
            .checked_mul(schedule.initial_rounds)
            .ok_or(sampled::Error::InvalidConfig)?;
        let mut planner = Self::sweep(step, model, budget);
        planner.config.actions = sampled::Widening::Fixed(width);
        planner.config.outcomes = sampled::Widening::Always;
        planner.config.schedule = schedule;
        planner.config.check()?;
        Ok(planner)
    }

    pub(super) fn sweep_batch<S, D>(
        &mut self,
        roots: &[(u64, &S)],
        guidance: Vec<Prediction<M::Parameters>>,
        trace: Lambda,
        width: u32,
        plans: &mut [sampled::Halving],
    ) -> SearchResult<M::Candidate, D, M::Error>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        let full = Outcomes::new(plans, roots.len(), self.config.simulations, width);
        let mut batch = self.frontier(roots, width, trace, full);
        self.run_sweep(roots, guidance, width, &mut batch)?;
        Ok(batch.readout.finish())
    }

    fn frontier<S, R>(
        &self,
        roots: &[(u64, &S)],
        width: u32,
        trace: Lambda,
        readout: R,
    ) -> Frontier<S, M::Parameters, R>
    where
        M: Proposal<S>,
    {
        // For one pass that normally caches outcomes, bound temporary successor rows by the larger axis. Respect all explicit limits.
        let limit = if self.batch_limit.is_none() && self.config.caches_outcomes() {
            roots.len().max(width as usize)
        } else {
            self.limit()
        };
        Frontier {
            readout,
            limit,
            live: Vec::new(),
            predictions: Vec::new(),
            trace,
        }
    }

    fn run_sweep<S, D>(
        &mut self,
        roots: &[(u64, &S)],
        guidance: Vec<Prediction<M::Parameters>>,
        width: u32,
        batch: &mut Frontier<S, M::Parameters, impl Readout<S, D, M>>,
    ) -> Result<(), Error<D, M::Error>>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        let budget = self.config.simulations;
        let scenarios = self.config.schedule.scenarios;
        let mut streams = Vec::new();
        for (row, ((seed, state), prediction)) in roots.iter().copied().zip(guidance).enumerate() {
            batch.readout.begin_root()?;
            // Match Tree::new. No UCT draws are needed in the initial rounds.
            let mut rng = Rng::new(seed);
            let mut dynamics = sampled::Worlds::new(&mut rng, scenarios);
            for slot in 0..width {
                let candidate = self
                    .model
                    .draw(state, &prediction.policy, slot as usize, &mut rng.fork())
                    .map_err(Error::Proposal)?;
                let action = self.model.action(candidate);
                batch.readout.open(state, &action, candidate, slot)?;
                let seed = dynamics.root(scenarios, slot as usize, 0);
                self.visit(batch, row, slot as usize, state, &action, seed)?;
            }
            if budget > width {
                streams.push(dynamics);
            }
        }
        self.finish_sweep(batch)?;
        let mut completed = width;
        let mut round = 1;
        while completed < budget {
            let slots = batch
                .readout
                .next_round(completed, width.min(budget - completed));
            if slots == 0 {
                break;
            }
            for (row, ((_, state), dynamics)) in roots.iter().copied().zip(&mut streams).enumerate()
            {
                for i in 0..slots as usize {
                    let (slot, candidate) = batch.readout.scheduled(row, i)?;
                    // Sequential streams must advance even for eliminated slots.
                    let seed = dynamics.root(scenarios, slot, round);
                    if let Some(candidate) = candidate {
                        let action = self.model.action(candidate);
                        self.visit(batch, row, slot, state, &action, seed)?;
                    }
                }
            }
            // Resolve each slot before revisiting it, even across a batch boundary.
            self.finish_sweep(batch)?;
            completed += slots;
            round += 1;
        }
        Ok(())
    }

    #[inline]
    fn visit<S, D>(
        &mut self,
        batch: &mut Frontier<S, M::Parameters, impl Readout<S, D, M>>,
        row: usize,
        slot: usize,
        state: &S,
        action: &M::Action,
        seed: u64,
    ) -> Result<(), Error<D, M::Error>>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        let step = (self.step)(state, action, &mut Rng::new(seed)).map_err(Error::Dynamics)?;
        check_step(&step)?;
        if step.backup(self.gamma).discount == 0. {
            batch.readout.observe(row, slot, step.reward, false)?;
        } else {
            batch.live.push((row, slot, step));
            if batch.live.len() == batch.limit {
                self.finish_sweep(batch)?;
            }
        }
        Ok(())
    }

    fn finish_sweep<S, D>(
        &mut self,
        batch: &mut Frontier<S, M::Parameters, impl Readout<S, D, M>>,
    ) -> Result<(), Error<D, M::Error>>
    where
        M: Proposal<S>,
    {
        if batch.live.is_empty() {
            return Ok(());
        }
        let states = batch
            .live
            .iter()
            .map(|(_, _, s)| &s.observation)
            .collect::<Vec<_>>();
        predict(&mut self.model, &states, &mut batch.predictions)?;
        for ((row, slot, step), prediction) in batch.live.drain(..).zip(batch.predictions.drain(..))
        {
            let edge = predicted_edge(&step, self.gamma, batch.trace, prediction.value);
            let expanded =
                step.end == super::End::Continuing && self.config.keeps_decision(1, edge.discount);
            let q = edge.apply(prediction.value);
            if !q.is_finite() {
                return Err(sampled::Error::InvalidUtility.into());
            }
            batch.readout.observe(row, slot, q, expanded)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod first;
#[cfg(test)]
mod repeated;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::planning::{
        Generator,
        proposals::_tests::{Guided, dynamics},
    };
    use crate::rl::{End, Policy};
    use crate::sampled::Widening;
    use std::num::NonZeroU32;

    #[test]
    fn a_generator_needs_no_root_value_in_a_tree_or_a_sweep() {
        let model = Generator::new(
            |_: &i32, rng| rng.open01(),
            |s| {
                assert_ne!(*s, 0, "unexpected root evaluation");
                1.
            },
        );
        let step = |&s: &i32, a: &f64, _: &mut Rng| Ok::<_, ()>(Step::new(s + 1, *a));
        let mut sweep = SampledPlanner::sweep(step, model, 4);
        assert!(sweep.act(&0, &mut Rng::new(1)).unwrap().info.value.unwrap() > 1.);
        let mut tree = SampledPlanner::new(step, model, 8);
        assert!(tree.act(&0, &mut Rng::new(1)).unwrap().info.value.unwrap() > 1.);
    }

    #[test]
    fn batch_matches_every_slot_and_successor_draw_in_independent_trees() {
        let mut fast = SampledPlanner::sweep(dynamics, Guided::default(), 8);
        fast.gamma = 0.5;
        let inputs = [(4, &0), (5, &3), (39, &2), (919, &1), (9, &5)];
        for lambda in [0., 0.3, 1.] {
            fast.lambda = lambda;
            fast.model.batches.clear();
            let actual = fast.search(&inputs).unwrap();
            assert_eq!(fast.model.batches.len(), 2);
            assert_eq!(fast.model.batches[0].len(), 5);
            assert_eq!(fast.model.batches[1].len(), 24);
            for (&root, result) in inputs.iter().zip(actual) {
                assert_eq!(
                    result,
                    repeated::reference(&fast, root, None).outcome().unwrap()
                );
            }
        }
        fast.gamma = 0.;
        fast.model.batches.clear();
        fast.search(&inputs).unwrap();
        assert_eq!(fast.model.batches.len(), 1);
    }

    #[test]
    fn every_scenario_mode_matches_the_tree_and_batch_chunks() {
        use crate::sampled::{RootSchedule, Scenarios};
        let roots = [(4, &0), (5, &3), (39, &2), (919, &1), (9, &5)];
        let mut sweep = SampledPlanner::sweep(dynamics, Guided::default(), 8);
        let mut chunked = SampledPlanner::new(dynamics, Guided::default(), 8).with_batch_limit(2);
        chunked.config.actions = Widening::Fixed(NonZeroU32::new(8).unwrap());
        chunked.config.max_depth = 1;
        chunked.config.outcomes = Widening::Always;
        sweep.config.schedule = RootSchedule {
            initial_rounds: 2,
            scenarios: Scenarios::Shared,
        };
        assert_eq!(
            sweep.search(&roots),
            Err(Error::Search(sampled::Error::InvalidConfig))
        );
        assert!(sweep.model.batches.is_empty());
        sweep.config.schedule = RootSchedule::default();
        let baseline = sweep.search(&roots).unwrap();
        for scenarios in [Scenarios::Sequential, Scenarios::BySlot, Scenarios::Shared] {
            let schedule = RootSchedule {
                scenarios,
                ..Default::default()
            };
            sweep.config.schedule = schedule;
            chunked.config.schedule = schedule;
            let actual = sweep.search(&roots).unwrap();
            if scenarios == Scenarios::Sequential {
                assert_eq!(actual, baseline);
            }
            assert_eq!(actual, chunked.search(&roots).unwrap());
            for (&root, result) in roots.iter().zip(&actual) {
                assert_eq!(
                    result,
                    &repeated::reference(&sweep, root, None).outcome().unwrap()
                );
            }
            for (a, b) in actual.iter().zip(&baseline) {
                assert!(
                    a.policy
                        .iter()
                        .map(|s| s.action)
                        .eq(b.policy.iter().map(|s| s.action))
                );
            }
        }
    }

    #[test]
    fn splitting_all_model_calls_preserves_each_draw_and_each_backup() {
        let roots = [(4, &0), (5, &3), (39, &2), (919, &1), (9, &5)];
        for actions in [Widening::Always, Widening::Sqrt] {
            let mut whole = SampledPlanner::new(dynamics, Guided::default(), 16);
            whole.config.actions = actions;
            let expected = whole.search(&roots).unwrap();
            if actions == Widening::Always {
                assert_eq!(whole.model.batches.len(), 2);
                assert!(expected.iter().all(|row| row.information_sets == 1));
            }
            for limit in [0, 2, 3, 7, 32] {
                let mut split =
                    SampledPlanner::new(dynamics, Guided::default(), 16).with_batch_limit(limit);
                split.config.actions = actions;
                assert_eq!(split.search(&roots).unwrap(), expected);
                assert!(
                    split
                        .model
                        .batches
                        .iter()
                        .all(|rows| !rows.is_empty() && rows.len() <= limit.max(1))
                );
            }
        }
    }

    #[test]
    fn a_sweep_plays_the_best_draw_and_rejects_nonfinite_successor_returns() {
        let mut a = SampledPlanner::sweep(
            |s: &f64, a: &f64, _: &mut Rng| {
                Ok::<_, ()>(Step {
                    end: End::Truncated,
                    ..Step::new(*s, *a + *s)
                })
            },
            Generator::new(|_: &f64, rng| rng.open01(), |s| *s),
            12,
        );
        let d = a.act(&0., &mut Rng::new(5)).unwrap();
        assert_eq!(d.info.value, Some(d.action));
        assert!(
            d.info
                .policy
                .iter()
                .all(|&(x, p)| x <= d.action && p == f64::from(x == d.action))
        );
        assert_eq!(
            a.search(&[(0, &f64::MAX)]),
            Err(Error::Search(sampled::Error::InvalidUtility))
        );
    }
}
