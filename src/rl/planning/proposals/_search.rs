//! One simulator protocol for UCT and sequential halving on generated actions.

use super::{
    End, Error, Lambda, Outcome, Prediction, Proposal, Rng, SampledPlanner, SearchResult, State,
    Step, Tree, check_batch, check_step, predict, predicted_edge, sampled,
};
use crate::rl::returns::ReturnPlan;
use crate::sampled::Finalists;
use std::num::NonZeroUsize;
use std::ops::ControlFlow;

type GuidedTree<'s, S, M> =
    Tree<(State<'s, S>, <M as Proposal<S>>::Parameters), <M as Proposal<S>>::Candidate>;
type Group<O, D, P> = Result<Vec<O>, Error<D, P>>;

// A winner needs no training labels and can be settled before the final visit.
enum Finish<'s, S, M: Proposal<S>, O> {
    Evidence(fn(&GuidedTree<'s, S, M>) -> Option<O>),
    Winner(fn(&M, M::Candidate) -> O),
}

impl<T, M> SampledPlanner<T, M> {
    /// Search a batch with explicit tree seeds. Returned means and counts can be read under several target rules without repeating the search. The batch size bounds the number of trees held at once. The trees borrow the roots for the call and own their simulated successors.
    ///
    /// # Errors
    ///
    /// Rejects invalid limits, discounts, values, or failed dynamics and predictions. No real environment is advanced.
    pub fn search<S, D>(&mut self, roots: &[(u64, &S)]) -> SearchResult<M::Candidate, D, M::Error>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        self.search_with(roots, None)
    }

    pub(super) fn search_with<S, D>(
        &mut self,
        roots: &[(u64, &S)],
        returns: Option<&ReturnPlan>,
    ) -> SearchResult<M::Candidate, D, M::Error>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        self.groups(
            roots,
            None,
            returns,
            Finish::Evidence(Tree::outcome),
            |_, o, _| Some(o),
        )
    }

    /// Return the physical action of each [visit winner](Outcome::best_slot).
    /// Uses the same tree seeds as [`Self::search`]. The planner can stop a tree once [`Tree::try_recommend`] proves its choice cannot change. Sweeps still batch across slots. Neither `play` nor `target` affects this readout.
    ///
    /// During fixed coverage, stopping one visit into a new round makes slot zero win regardless of the returns. Then the first successful backup settles the visit winner. Finish the round or call [`Self::search`] and use [`Outcome::best_mean_slot`] to compare all slots by return.
    ///
    /// Agreement with a successful full search requires predictions independent of batch composition and simulations and proposals determined by their inputs and supplied random streams. Use [`Self::search`] for values or training labels. Skipping a visit can change both. For fresh sweeps with known return limits see [`Self::recommend_bounded`].
    ///
    /// # Errors
    ///
    /// As for [`Self::search`] on the work performed. A skipped simulation could have failed.
    pub fn recommend<S, D>(&mut self, roots: &[(u64, &S)]) -> Group<M::Action, D, M::Error>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        self.groups(
            roots,
            None,
            None,
            Finish::Winner(M::action),
            |model, out, _| out.best().map(|candidate| model.action(candidate)),
        )
    }

    pub(super) fn trace<D, P>(&self) -> Result<Lambda, Error<D, P>> {
        if !(0.0..=1.0).contains(&self.gamma) {
            return Err(sampled::Error::InvalidDiscount.into());
        }
        Lambda::new(self.lambda).map_err(|_| Error::InvalidLambda)
    }

    pub(super) fn root_predictions<S, D>(
        &mut self,
        group: &[(u64, &S)],
    ) -> Group<Prediction<M::Parameters>, D, M::Error>
    where
        M: Proposal<S>,
    {
        let states = group.iter().map(|&(_, s)| s).collect::<Vec<_>>();
        let mut outputs = Vec::with_capacity(group.len());
        self.model
            .predict_root(&states, &mut outputs)
            .map_err(Error::Proposal)?;
        check_batch(group.len(), &outputs)?;
        Ok(outputs)
    }

    /// Evaluate generated actions with sequential halving at the root. The minimum is a lower bound on the number retained. A small budget can end before reaching it. Use a value above the number of elite actions to keep in a subsequent distribution update. See [`Tree::new_halving`] for tie breaking and simulator seeds. The planner batches predictions across roots and surviving slots while the schedule guarantees a fresh outcome on every visit. This includes repeated actions when the outcome width admits every draw. The default batch limit uses the larger of the root count and the number of initial slots. Paired estimates still require shared scenarios and fresh outcomes.
    ///
    /// ```
    /// use arbolearn::rl::{Step, planning::{Generator, SampledPlanner}};
    /// use arbolearn::rng::Rng;
    /// use arbolearn::sampled::{Scenarios, Widening};
    ///
    /// let model = Generator::new(|_: &(), rng| rng.open01(), |_| 0.);
    /// let step = |_: &(), a: &f64, rng: &mut Rng| {
    ///     Ok::<_, ()>(Step::terminal((), a + rng.open01()))
    /// };
    /// let mut planner = SampledPlanner::new(step, model, 16);
    /// planner.config.outcomes = Widening::Always;
    /// planner.config.schedule.scenarios = Scenarios::Shared;
    /// let rows = planner.search_halving(&[(32, &())], 2)?;
    /// assert_eq!(rows[0].root().policy.len(), 4); // sqrt(16) proposals
    /// let finalists = rows[0].retained();
    /// assert_eq!(finalists.policy.len(), 2);
    /// assert_eq!(rows[0].root().policy.iter().map(|m| m.visits).sum::<u32>(), 16);
    /// assert!(finalists.policy.iter().all(|m| m.visits == 6));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires valid predictions, dynamics, and discounts, and a feasible root menu with full initial coverage as in [`sampled::TreeConfig::check_halving`].
    pub fn search_halving<S, D>(
        &mut self,
        roots: &[(u64, &S)],
        minimum: u32,
    ) -> Group<Finalists<M::Candidate>, D, M::Error>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        self.halving_with(roots, minimum, None)
    }

    pub(super) fn halving_with<S, D>(
        &mut self,
        roots: &[(u64, &S)],
        minimum: u32,
        returns: Option<&ReturnPlan>,
    ) -> Group<Finalists<M::Candidate>, D, M::Error>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        let config = self.config;
        self.groups(
            roots,
            Some(minimum),
            returns,
            Finish::Evidence(Tree::finalists),
            |_, o, plan| {
                Some(match plan {
                    Some(p) => p.result(o),
                    None => Finalists::single_round(o, config),
                })
            },
        )
    }

    fn groups<'s, S, D, O>(
        &mut self,
        roots: &[(u64, &'s S)],
        minimum: Option<u32>,
        returns: Option<&ReturnPlan>,
        finish: Finish<'s, S, M, O>,
        all: impl Fn(&M, Outcome<M::Candidate>, Option<&sampled::Halving>) -> Option<O>,
    ) -> Group<O, D, M::Error>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        if roots.is_empty() {
            return Ok(Vec::new());
        }
        let prepared = self.config.prepare(minimum)?;
        let fixed = self.trace()?;
        let trace = |depth: u32| {
            if let Some(plan) = returns
                && let Some(d) = NonZeroUsize::new(depth as usize)
            {
                fixed.compose(plan.lambda(d))
            } else {
                fixed
            }
        };
        // Route a forced winner through the tree for one successful backup.
        // Evidence and training targets still use every row.
        let sweep = match finish {
            Finish::Winner(_) if self.config.forced_first_width().is_some() => None,
            _ => prepared.sweep_width(),
        };
        let mut results = if sweep.is_some() && roots.len() <= self.limit() {
            Vec::new()
        } else {
            Vec::with_capacity(roots.len())
        };
        for group in roots.chunks(self.limit()) {
            let mut outputs = self.root_predictions(group)?;
            if let Some(width) = sweep {
                let mut plans = Vec::new();
                if self.config.simulations > width
                    && let Some(make) = prepared.halving()
                {
                    plans.reserve_exact(group.len());
                    for &(seed, _) in group {
                        plans.push(make(seed)?);
                    }
                }
                let rows = self.sweep_batch(group, outputs, trace(1), width, &mut plans)?;
                let batch = rows.into_iter().enumerate().map(|(i, o)| {
                    all(&self.model, o, plans.get(i))
                        .ok_or(Error::Search(sampled::Error::InvalidRoot))
                });
                if group.len() == roots.len() {
                    return batch.collect();
                }
                for row in batch {
                    results.push(row?);
                }
                continue;
            }
            let mut trees = Vec::with_capacity(group.len());
            for (&(seed, state), prediction) in group.iter().zip(outputs.drain(..)) {
                let root = (State::Root(state), prediction.policy);
                trees.push(prepared.start(root, seed)?);
            }
            match finish {
                Finish::Evidence(read) => {
                    self.drive(&mut trees, &mut outputs, trace, &mut [])?;
                    for t in &trees {
                        results.push(read(t).ok_or(sampled::Error::InvalidRoot)?);
                    }
                }
                Finish::Winner(action) => {
                    let mut choices = vec![None; trees.len()];
                    self.drive(&mut trees, &mut outputs, trace, &mut choices)?;
                    for choice in choices {
                        results.push(action(
                            &self.model,
                            choice.ok_or(sampled::Error::InvalidRoot)?,
                        ));
                    }
                }
            }
        }
        Ok(results)
    }

    fn drive<S, D>(
        &mut self,
        trees: &mut [GuidedTree<'_, S, M>],
        outputs: &mut Vec<Prediction<M::Parameters>>,
        trace: impl Fn(u32) -> Lambda,
        choices: &mut [Option<M::Candidate>],
    ) -> Result<(), Error<D, M::Error>>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        let mut leaves = Vec::with_capacity(trees.len());
        loop {
            for (i, tree) in trees.iter_mut().enumerate() {
                loop {
                    let draw =
                        |(state, params): &(State<'_, S>, M::Parameters), slot, rng: &mut Rng| {
                            self.model
                                .draw(state.get(), params, slot, rng)
                                .map_err(Error::Proposal)
                        };
                    let request = if let Some(choice) = choices.get_mut(i) {
                        if choice.is_some() {
                            break;
                        }
                        match tree.try_recommend(draw)? {
                            ControlFlow::Break((_, candidate)) => {
                                *choice = Some(candidate);
                                break;
                            }
                            ControlFlow::Continue(request) => request,
                        }
                    } else {
                        let Some(request) = tree.try_request(draw)? else {
                            break;
                        };
                        request
                    };
                    let action = self.model.action(request.action);
                    let step =
                        (self.step)(request.state.0.get(), &action, &mut Rng::new(request.seed))
                            .map_err(Error::Dynamics)?;
                    check_step(&step)?;
                    let edge = step.backup(self.gamma);
                    if edge.discount == 0. {
                        tree.resolve(edge, 0., None)?;
                        continue;
                    }
                    // Depth belongs to this request, not the inference round.
                    // Trees can advance through cached outcomes independently.
                    leaves.push((i, step, trace(request.depth)));
                    break;
                }
            }
            if leaves.is_empty() {
                break;
            }
            let states: Vec<_> = leaves
                .iter()
                .map(|(_, step, _)| &step.observation)
                .collect();
            predict(&mut self.model, &states, outputs)?;
            for ((i, step, decay), prediction) in leaves.drain(..).zip(outputs.drain(..)) {
                let edge = predicted_edge(&step, self.gamma, decay, prediction.value);
                let tree = trees
                    .get_mut(i)
                    .ok_or(sampled::Error::InconsistentInformation)?;
                let value = prediction.value;
                if step.end == End::Truncated {
                    tree.resolve(edge, value, None)?;
                } else {
                    tree.resolve(
                        edge,
                        value,
                        Some((State::Child(step.observation), prediction.policy)),
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
