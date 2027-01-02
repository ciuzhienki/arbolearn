//! One shared draw stream for equal allocation and successive elimination.

use super::{CrossEntropy, Draw, Error};
use crate::root::{BranchRule, Rule};
use crate::sampled::{Finalists, HalvingBudget, HalvingRequest, HalvingRoot};

impl CrossEntropy {
    /// Fit the elites from one generation of a [`HalvingRoot`]. The
    /// score callback returns one reward per episode in scenario order.
    /// Start a fresh RNG from `request.seed` for each candidate so that
    /// the first draws in the phase agree. Use [`Self::step_halving_batch`]
    /// to evaluate a whole phase at once.
    ///
    /// ```
    /// use arbolearn::rl::evolution::{CemConfig, CrossEntropy};
    /// use arbolearn::sampled::HalvingBudget;
    /// let cfg = CemConfig { population: 8, elite: 2, floor: 0.01 };
    /// let mut search = CrossEntropy::new(vec![0.], 1., cfg, 42)?;
    /// let budget = HalvingBudget { episodes: 31, initial_rounds: 1, finalists: 2 };
    /// let result = search.step_halving(budget, |x, request| {
    ///     Ok::<_, std::convert::Infallible>(vec![-(x[0] - 2.).abs(); request.episodes])
    /// })?;
    /// assert_eq!(result.root().policy.iter().map(|a| a.visits).sum::<u32>(), 31);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As for [`Self::step_halving_batch`]. The minimum number of
    /// finalists must cover the configured elite count.
    pub fn step_halving<E>(
        &mut self,
        budget: HalvingBudget,
        mut score: impl FnMut(&[f64], HalvingRequest) -> Result<Vec<f64>, E>,
    ) -> Result<Finalists<Vec<f64>>, Error<E>> {
        let rule = Rule::Elite(self.config.elite);
        // Every slot was issued by the root that owns `all`.
        #[allow(clippy::indexing_slicing)]
        self.step_halving_batch(budget, rule, |all, requests| {
            requests.iter().map(|&r| score(&all[r.slot], r)).collect()
        })
    }

    /// Score all pending slots of each phase together. Look up actions
    /// by their original slot. Return one row per request in the given
    /// order, with one return per episode. The rule is applied only to
    /// the [paired survivors](Self::fit_paired). The result keeps all
    /// raw visits, including those of eliminated candidates.
    ///
    /// The seed and proposals match [`Self::step_batch_with_rule`] from
    /// the same optimizer state. A generation of tied comparisons leaves
    /// the distribution unchanged and still advances the proposal stream.
    ///
    /// # Errors
    ///
    /// Rejects an infeasible budget or invalid rule for the minimum
    /// survivor count before drawing the population. Evaluation errors,
    /// incorrect shapes and non-finite scores also fail the generation.
    /// Both the distribution and the stream roll back on error.
    pub fn step_halving_batch<E>(
        &mut self,
        budget: HalvingBudget,
        rule: impl Into<BranchRule>,
        mut score: impl FnMut(&[Vec<f64>], &[HalvingRequest]) -> Result<Vec<Vec<f64>>, E>,
    ) -> Result<Finalists<Vec<f64>>, Error<E>> {
        let rule = rule.into();
        rule.validate_for::<f64>(budget.finalists as usize)
            .map_err(|_| Error::InvalidPolicy)?;
        budget
            .check_coverage(self.config.population)
            .map_err(Error::Halving)?;
        let Draw {
            rng,
            seed,
            population,
        } = self.draw_population()?;
        let mut root = HalvingRoot::new(population, seed, budget).map_err(Error::Halving)?;
        let mut requests = Vec::new();
        while root.next_request().is_some() {
            requests.clear();
            requests.extend(root.requests());
            let rows = score(root.actions(), &requests).map_err(Error::Evaluation)?;
            if rows.len() != requests.len() {
                return Err(Error::ScoreCount);
            }
            for (request, row) in requests.drain(..).zip(rows) {
                root.submit(request, &row).map_err(Error::Halving)?;
            }
        }
        let result = root.finish().ok_or(Error::ScoreCount)?;
        self.fit_shared(&result, rule)?;
        self.rng = rng;
        Ok(result)
    }
}
