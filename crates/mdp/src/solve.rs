//! Synchronous sweeps, stable tie breaking, and exact screening.

use super::{Error, Mdp, Row, Solution, kernel};

mod _fixed;
mod _rivals;

impl Mdp {
    /// Synchronous maximizing updates from zero. Ties use the lower index. Check [`Solution::residual`] for convergence, particularly at a discount of one.
    ///
    /// After ten ordinary sweeps this can prove that a winner remains strictly best at every later check. Recompute its score and skip its challengers. The final residual check and all updates match [`Self::dense_value_iteration`].
    ///
    /// Try this only with a discount strictly between zero and one, at least four action slots, more stochastic actions than states, room for another update, and a last residual times the discount above tolerance. A failed proof or low coverage leaves full scans available.
    ///
    /// Optional storage costs three indices and three `f64` values per state, at most one eighth of the transition table payload. If it cannot be reserved the solve continues with full scans. Use [`Self::dense_value_iteration`] to avoid this allocation or
    /// [`Self::screened_value_iteration`] for a bound that can also apply at unit discount.
    ///
    /// # Errors
    ///
    /// Rejects a discount outside [0, 1], a non-finite or negative tolerance, a zero limit, and non-finite action values.
    pub fn value_iteration(
        &self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
    ) -> Result<Solution, Error> {
        self.maximize(gamma, tolerance, limit, Scans::Automatic)
    }

    /// Compute [`Self::value_iteration`] with a full scan of every legal action on every check.
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::value_iteration`].
    pub fn dense_value_iteration(
        &self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
    ) -> Result<Solution, Error> {
        self.maximize(gamma, tolerance, limit, Scans::Dense)
    }

    /// Compute the same solution as [`Self::value_iteration`], skipping actions whose scores provably cannot win this check.
    ///
    /// Useful for many updates with wide action sets and persistent gaps. Each check recomputes the leaders. Close contests can require a full scan. The first nine checks always use full scans, and narrow models stay on that path.
    ///
    /// Screening requests four extra indices and two `f64` values per state. If reservation fails, the solver continues with full scans. Use [`Self::dense_value_iteration`] to avoid this allocation.
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::value_iteration`], including non-finite scores of losing actions.
    pub fn screened_value_iteration(
        &self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
    ) -> Result<Solution, Error> {
        self.maximize(gamma, tolerance, limit, Scans::Screened)
    }

    fn maximize(
        &self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
        scans: Scans,
    ) -> Result<Solution, Error> {
        let mut actions = vec![None; self.states()];
        let mut rivals = None;
        let mut fixed: Option<_fixed::Fixed> = None;
        let (values, sweeps, residual) =
            kernel::synchronous(self, gamma, tolerance, limit, |sweeps, values, next| {
                // The one-step bound starts on the tenth check. A failing check can end early.
                if scans == Scans::Screened && sweeps == 9 && limit > 9 && gamma > 0. {
                    rivals = _rivals::Rivals::new(self, values);
                }
                if let Some(cache) = &mut rivals {
                    return cache.apply(self, &mut actions, values, gamma, next);
                }
                if let Some(proof) = &mut fixed
                    && (proof.active || sweeps == proof.check)
                {
                    return proof.apply(
                        self,
                        &mut actions,
                        values,
                        gamma,
                        next,
                        sweeps == proof.check,
                    );
                }

                let residual = self.full_scan(&mut actions, values, gamma, next)?;
                // The discounted residual is a cost hint only. It never decides convergence.
                if scans == Scans::Automatic
                    && sweeps == _fixed::FIRST - 1
                    && limit > _fixed::FIRST
                    && gamma * residual > tolerance
                {
                    fixed = _fixed::Fixed::new(self, next, gamma);
                }
                Ok(residual)
            })?;
        Ok(Solution {
            values,
            actions,
            sweeps,
            residual,
        })
    }

    // A direct loop lets the compiler keep the winning pair in registers across actions. Evaluate every legal score, including losing actions that could report an error.
    #[inline]
    fn best_action(row: &Row, gamma: f64, values: &[f64]) -> Result<Option<(usize, f64)>, Error> {
        let Some((&first, others)) = row.legal.split_first() else {
            return Ok(None);
        };
        let score = |action: usize| {
            let law = row.actions.get(action).ok_or(Error::Shape)?;
            Self::score(law, gamma, values)
        };
        let mut best = (first, score(first)?);
        for &action in others {
            let q = score(action)?;
            if q > best.1 {
                best = (action, q);
            }
        }
        Ok(Some(best))
    }

    // Argmax has no parameters or prior to validate. Stream the immutable legal slots once.
    fn full_scan(
        &self,
        actions: &mut [Option<usize>],
        values: &[f64],
        gamma: f64,
        next: &mut [f64],
    ) -> Result<f64, Error> {
        let mut residual = 0_f64;
        for ((row, choice), (q, old)) in self
            .rows
            .iter()
            .zip(actions)
            .zip(next.iter_mut().zip(values))
        {
            *q = if let Some((action, score)) = Self::best_action(row, gamma, values)? {
                *choice = Some(action);
                score
            } else {
                0.
            };
            residual = residual.max((*q - old).abs());
        }
        Ok(residual)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scans {
    Dense,
    Automatic,
    Screened,
}
