//! Reuse each teacher prediction across every start and candidate horizon.

use super::{
    _targets::Decision, Backup, Forecast, Lambda, NonZeroUsize, ReturnPlan, Transition, Utility,
    finite,
};
use crate::rl::{
    ActionEvaluator,
    returns::{
        _reanalyze::{continuation, missing, predictions},
        TraceConfig, TraceError, reanalyze_returns,
    },
};

impl ReturnPlan {
    /// Refresh the return for every recorded action with a frozen table,
    /// network or search. Supply one chronological stream of observed or
    /// simulated transitions. The plan replaces the fixed lambda in
    /// [`reanalyze_returns`]. Each start uses the same mixture from depth one.
    ///
    /// Pass `|_| None` for Tree Backup or the probability of the recorded
    /// action at collection for Retrace. The correction uses the following
    /// action and stops at a reset. A live cut uses its final observation.
    /// A one-step plan needs no actions and also accepts shuffled rows.
    ///
    /// Each live edge at index `i` makes one query with seed `seed + i`
    /// (wrapping), independent of the batch limit. Keep the predictions
    /// fixed across calls, including the state value with or without an
    /// action. A batch limit bounds simultaneous predictions. The pass
    /// stores the estimates and shares the same blocks as [`Self::targets`].
    ///
    /// # Errors
    ///
    /// Checks the same inputs as [`reanalyze_returns`] and requires finite
    /// returns at every active depth. No partial labels are returned.
    ///
    /// ```
    /// use arbolearn::rl::{Discrete, Step, Transition, control::{EpsilonGreedy, QTable},
    ///     returns::ReturnFit};
    /// use std::num::NonZeroUsize;
    /// let rows = [
    ///     Transition { observation: Discrete::new(0, [0]), action: 0, info: 1.,
    ///         next: Step::new(Discrete::new(1, [0, 1]), 1.) },
    ///     Transition { observation: Discrete::new(1, [0, 1]), action: 1, info: 0.5,
    ///         next: Step::terminal(Discrete::new(2, []), 4.) },
    /// ];
    /// let table = QTable::default();
    /// let mut teacher = table.policy(EpsilonGreedy::UNIFORM);
    /// let mut fit = ReturnFit::new(NonZeroUsize::new(2).unwrap());
    /// let samples = fit.freeze().reanalyze_forecasts(&rows, &mut teacher, 0.5, 7, None, |&p| Some(p))?;
    /// // A separate evaluation of the first state and action gives 2.
    /// fit.observe(samples.into_iter().next().unwrap(), 2.)?;
    /// let plan = fit.freeze();
    /// assert_eq!(plan.weights().collect::<Vec<_>>(), [(1, 0.5), (2, 0.5)]);
    /// let labels = plan.reanalyze(&rows, &mut teacher, 0.5, 7, None, |&p| Some(p))?;
    /// assert_eq!(labels, [2., 4.]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn reanalyze<O, A, R: Utility, I, T: ActionEvaluator<O, A, R> + ?Sized>(
        &self,
        rows: &[Transition<O, A, R, I>],
        target: &mut T,
        gamma: f64,
        seed: u64,
        batch_limit: Option<NonZeroUsize>,
        behavior: impl FnMut(&I) -> Option<f64>,
    ) -> Result<Vec<R>, TraceError<T::Error>> {
        let (first, last) = self.active();
        let config = TraceConfig {
            gamma,
            seed,
            batch_limit,
            lambda: f64::from(last > 1),
        };
        if last == 1 || first >= rows.len() {
            return reanalyze_returns(rows, target, config, behavior);
        }
        self.refresh(rows, target, config, behavior, last, None)
    }

    /// As [`Self::reanalyze`], but also save every candidate return for
    /// [`super::ReturnFit::observe`]. Predictions and trace corrections are
    /// shared across all starts, including when the current plan only uses
    /// one step. Select independent starts and references for calibration.
    /// A candidate that reaches a live cut bootstraps at that observation.
    ///
    /// # Errors
    ///
    /// As for [`Self::reanalyze`], including checks at inactive depths.
    pub fn reanalyze_forecasts<O, A, R: Utility, I, T: ActionEvaluator<O, A, R> + ?Sized>(
        &self,
        rows: &[Transition<O, A, R, I>],
        target: &mut T,
        gamma: f64,
        seed: u64,
        batch_limit: Option<NonZeroUsize>,
        behavior: impl FnMut(&I) -> Option<f64>,
    ) -> Result<Vec<Forecast<R>>, TraceError<T::Error>> {
        let config = TraceConfig {
            gamma,
            seed,
            batch_limit,
            lambda: f64::from(self.limit.get() > 1),
        };
        let mut forecasts = Vec::with_capacity(rows.len());
        self.refresh(
            rows,
            target,
            config,
            behavior,
            self.limit.get(),
            Some(&mut forecasts),
        )?;
        Ok(forecasts)
    }

    fn refresh<O, A, R: Utility, I, T: ActionEvaluator<O, A, R> + ?Sized>(
        &self,
        rows: &[Transition<O, A, R, I>],
        target: &mut T,
        config: TraceConfig,
        mut behavior: impl FnMut(&I) -> Option<f64>,
        last: usize,
        forecasts: Option<&mut Vec<Forecast<R>>>,
    ) -> Result<Vec<R>, TraceError<T::Error>> {
        let mut estimates = predictions(rows, target, config, None)?.into_iter();
        let mut path = Vec::with_capacity(rows.len());
        let mut labels = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let step = row.next.backup(config.gamma);
            let mut decision = Decision {
                step,
                branch: [(Backup::identity(), R::zero())],
                cut: true,
            };
            let leaf = if step.discount == 0. {
                R::zero()
            } else {
                let estimate = estimates.next().ok_or_else(missing)?;
                if let Some(next) = rows.get(i + 1).filter(|_| !row.next.end.done() && last > 1) {
                    let trace = continuation(estimate, behavior(&next.info));
                    // Trace::edge gives r + d (V + c (G - Q)). Stop at
                    // r + d V here. A join adds d c (G - Q) only once.
                    let (reward, q, discount) = trace.terms(Lambda(1.))?;
                    decision.branch = [(Backup { reward, discount }, q)];
                    decision.cut = false;
                    R::zero()
                } else {
                    finite(estimate.value)?
                }
            };
            labels.push(leaf);
            path.push(decision);
        }
        drop(estimates);
        self.combine(&path, &mut labels, last, |&row| row, forecasts)?;
        Ok(labels)
    }
}
