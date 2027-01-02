//! Use one root policy for greedy, expected, and double estimates. A batch sees its own earlier writes in the selector, keeping the critic fixed when supplied.

use super::*;
use crate::utility::Backup;

impl<S: Eq + Hash + Clone, A: Eq + Hash + Clone> QTable<S, A> {
    /// One Q-learning update. A time limit bootstraps from the final observation.
    ///
    /// # Errors
    ///
    /// Same validation as [`Self::expected_sarsa`].
    pub fn q_learning<I>(
        &mut self,
        row: &Transition<Discrete<S, A>, A, f64, I>,
        alpha: f64,
        gamma: f64,
    ) -> Result<Update, Error> {
        self.expected_sarsa(row, alpha, gamma, EpsilonGreedy::GREEDY)
    }

    /// Update toward the expected return at the next decision. Pass the collection policy for on-policy expected SARSA. Accepts [`EpsilonGreedy`], any [`Rule`], or a prior update. A soft prior charges the actor for the policy change. Each legal action counts once, so [`Rule::Visits`] is uniform. Terminal and zero-discount steps need no next decision.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid actions, non-finite values, or parameters outside their domains.
    pub fn expected_sarsa<I>(
        &mut self,
        row: &Transition<Discrete<S, A>, A, f64, I>,
        alpha: f64,
        gamma: f64,
        policy: impl DecisionRule<Discrete<S, A>, A>,
    ) -> Result<Update, Error> {
        self.learner(alpha, gamma, policy)?.update_one(row)
    }

    /// Borrow the table for ordered batch updates, including [`crate::rl::training::ReplayTrainer`]. Pass [`Rule::GREEDY`] for Q-learning or the desired next-action rule for expected SARSA. Check the rule against each live successor before committing the batch.
    ///
    /// # Errors
    ///
    /// Rejects invalid learning rates or discounts before accessing the replay buffer.
    pub fn learner<R: DecisionRule<Discrete<S, A>, A>>(
        &mut self,
        alpha: f64,
        gamma: f64,
        policy: R,
    ) -> Result<TableLearner<'_, S, A, R>, Error> {
        check_rates(alpha, gamma)?;
        policy.branch_rule().check_for::<f64>()?;
        Ok(TableLearner {
            table: self,
            critic: None,
            alpha,
            gamma,
            policy,
        })
    }
}

fn check_alpha(alpha: f64) -> Result<(), Error> {
    if !(0.0 < alpha && alpha <= 1.0) {
        return Err(Error::InvalidLearningRate);
    }
    Ok(())
}

fn check_rates(alpha: f64, gamma: f64) -> Result<(), Error> {
    check_alpha(alpha)?;
    if !(0.0..=1.0).contains(&gamma) {
        return Err(Error::InvalidDiscount);
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Label<R> {
    Expected { gamma: f64, policy: R },
    Return(f64),
}

// Keep the successor estimate separate so replay priorities and updates
// use the same selection, legal set, and cutoff without rounding twice.
struct Estimate {
    before: f64,
    edge: Backup<f64>,
    future: f64,
}

fn estimate<S: Eq + Hash, A: Eq + Hash, I>(
    table: &QTable<S, A>,
    critic: Option<&QTable<S, A>>,
    row: &Transition<Discrete<S, A>, A, f64, I>,
    label: Label<&impl DecisionRule<Discrete<S, A>, A>>,
    pending: impl Fn(&S, &A) -> Option<f64>,
) -> Result<Estimate, Error> {
    if matches!(label, Label::Expected { .. }) && !(0.0..=1.0).contains(&row.next.discount) {
        return Err(Error::InvalidDiscount);
    }
    let obs = &row.observation;
    obs.check_actions()?;
    if !obs.actions.contains(&row.action) {
        return Err(Error::IllegalAction);
    }
    let before =
        pending(&obs.state, &row.action).unwrap_or_else(|| table.value(&obs.state, &row.action));
    let (edge, future) = match label {
        // A supplied return already includes all downstream rewards.
        Label::Return(reward) => (
            Backup {
                reward,
                discount: 0.,
            },
            0.,
        ),
        Label::Expected { gamma, policy } => {
            let edge = row.next.backup(gamma);
            let future = if edge.discount == 0. {
                0.
            } else {
                let next = &row.next.observation;
                table.expected_with(next, policy, critic, |a| pending(&next.state, a))?
            };
            (edge, future)
        }
    };
    Ok(Estimate {
        before,
        edge,
        future,
    })
}

fn blend(estimate: Estimate, alpha: f64) -> Result<Update, Error> {
    let before = estimate.before;
    let target = estimate.edge.apply(estimate.future);
    if !target.is_finite() {
        return Err(Error::NonFinite);
    }
    let delta = target - before;
    let after = if alpha == 1.0 {
        target
    } else if delta.is_finite() {
        before + alpha * delta
    } else {
        (1.0 - alpha) * before + alpha * target
    };
    if !after.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(Update {
        before,
        target,
        after,
    })
}

/// Batch updates in sample order. Repeated pairs see preceding updates in the same batch. Any invalid row prevents the entire batch from changing the table.
pub struct TableLearner<'a, S, A, R = Rule> {
    table: &'a mut QTable<S, A>,
    critic: Option<&'a QTable<S, A>>,
    alpha: f64,
    gamma: f64,
    policy: R,
}

impl<'a, S: Eq + Hash + Clone, A: Eq + Hash + Clone, R: DecisionRule<Discrete<S, A>, A>>
    TableLearner<'a, S, A, R>
{
    /// Evaluate the selector's next-action distribution using this second table. The critic remains fixed during the batch. For Double Q-learning use [`Rule::Argmax`] and alternate the roles of the two tables between updates. Other rules give the corresponding expected backup.
    ///
    /// ```
    /// use arbolearn::rl::{Discrete, Step, Transition, control::QTable};
    /// use arbolearn::root::Rule;
    /// let mut online = QTable::default();
    /// let mut critic = QTable::default();
    /// critic.set(1, 3, -4.)?;
    /// critic.set(1, 7, 12.)?;
    /// let row = Transition {
    ///     observation: Discrete::new(0, [5]), action: 5, info: (),
    ///     next: Step::new(Discrete::new(1, [3, 7]), 1.),
    /// };
    /// let change = online.learner(1., 0.25, Rule::Argmax)?
    ///     .with_critic(&critic).update_one(&row)?;
    /// assert_eq!(change.target, 0.);
    /// # Ok::<(), arbolearn::rl::control::Error>(())
    /// ```
    #[must_use]
    pub fn with_critic(mut self, critic: &'a QTable<S, A>) -> Self {
        self.critic = Some(critic);
        self
    }

    /// Fit ordered (transition, weight) pairs. Each weight scales this learner's rate for just that update. Use [`crate::rl::training::PrioritySample::uniform_weight`] to correct one replay draw. Repeated pairs see earlier updates. A fixed critic stays fixed.
    ///
    /// With full correction, let `min` and `total` be the minimum and sum of the positive priorities of all `N` live rows. In exact arithmetic, `0 < rate <= N * min / total` keeps every effective rate in `(0, 1]`.
    ///
    /// Recheck the bound when priorities change, or use `low / high` as a conservative upper bound if priorities stay in a fixed positive range `[low, high]`. Retrying an unchanged replay at the same rate repeats a rejected step.
    ///
    /// # Errors
    ///
    /// Rejects an invalid transition or an effective rate outside `(0, 1]`.
    /// The entire table stays unchanged on failure.
    pub fn update_weighted<'r, I: 'r>(
        &mut self,
        rows: impl IntoIterator<Item = (&'r Transition<Discrete<S, A>, A, f64, I>, f64)>,
    ) -> Result<Vec<Update>, Error>
    where
        S: 'r,
        A: 'r,
    {
        let labels = rows.into_iter().map(|(row, weight)| {
            (
                row,
                self.alpha * weight,
                Label::Expected {
                    gamma: self.gamma,
                    policy: &self.policy,
                },
            )
        });
        self.table.update_batch(labels, self.critic)
    }

    fn prediction<I>(
        &self,
        row: &Transition<Discrete<S, A>, A, f64, I>,
    ) -> Result<Estimate, Error> {
        estimate(
            self.table,
            self.critic,
            row,
            Label::Expected {
                gamma: self.gamma,
                policy: &self.policy,
            },
            |_, _| None,
        )
    }

    /// Read the signed TD error for a replay priority without changing the table.
    /// Uses the same successor rule and optional critic as [`Self::update_one`].
    /// A time limit bootstraps from the final observation. A terminal or zero
    /// discount needs no successor actions. The learning rate has no effect.
    ///
    /// # Errors
    ///
    /// Rejects invalid transitions, invalid live decisions and non-finite residuals.
    pub fn td_error<I>(&self, row: &Transition<Discrete<S, A>, A, f64, I>) -> Result<f64, Error> {
        let estimate = self.prediction(row)?;
        let delta = estimate.edge.td_error(estimate.before, estimate.future);
        delta.is_finite().then_some(delta).ok_or(Error::NonFinite)
    }

    /// Apply one update without allocating a batch or a staging map.
    ///
    /// # Errors
    ///
    /// As for [`QTable::expected_sarsa`]. Every validation happens before the write.
    pub fn update_one<I>(
        &mut self,
        row: &Transition<Discrete<S, A>, A, f64, I>,
    ) -> Result<Update, Error> {
        let update = blend(self.prediction(row)?, self.alpha)?;
        self.table.set(
            row.observation.state.clone(),
            row.action.clone(),
            update.after,
        )?;
        Ok(update)
    }
}

impl<S: Eq + Hash + Clone, A: Eq + Hash + Clone, I, R: DecisionRule<Discrete<S, A>, A>>
    Learner<Transition<Discrete<S, A>, A, f64, I>> for TableLearner<'_, S, A, R>
{
    type Report = Vec<Update>;
    type Error = Error;

    fn update(
        &mut self,
        rows: &[&Transition<Discrete<S, A>, A, f64, I>],
    ) -> Result<Vec<Update>, Error> {
        self.update_weighted(rows.iter().map(|&row| (row, 1.)))
    }
}

impl<S: Eq + Hash + Clone, A: Eq + Hash + Clone> QTable<S, A> {
    /// Fit complete targets for the recorded actions, for example from [`crate::rl::returns::reanalyze_returns`] or a search at each successor. As with `Dqn::update_returns` in the optional Burn package, only the observation and action are read. No reward or discount is applied again.
    ///
    /// Repeated pairs see previous updates in order. A failure leaves the whole table unchanged.
    ///
    /// # Errors
    ///
    /// Requires one finite target per row, a legal recorded action and a learning rate in `(0, 1]`.
    pub fn update_returns<I>(
        &mut self,
        rows: &[&Transition<Discrete<S, A>, A, f64, I>],
        targets: &[f64],
        alpha: f64,
    ) -> Result<Vec<Update>, Error> {
        check_alpha(alpha)?;
        if rows.len() != targets.len() {
            return Err(Error::WrongValueCount);
        }
        self.update_weighted_returns(
            rows.iter()
                .zip(targets)
                .map(|(&row, &target)| (row, target, 1.)),
            alpha,
        )
    }

    /// Fit ordered (transition, full return, weight) triples. The weight
    /// scales the base rate. As in [`Self::update_returns`] the provided
    /// target already includes any immediate reward and continuation.
    ///
    /// # Errors
    ///
    /// Requires legal actions, finite targets and rates in `(0, 1]` before
    /// and after scaling. No writes are committed if any row fails.
    pub fn update_weighted_returns<'r, I: 'r>(
        &mut self,
        rows: impl IntoIterator<Item = (&'r Transition<Discrete<S, A>, A, f64, I>, f64, f64)>,
        alpha: f64,
    ) -> Result<Vec<Update>, Error>
    where
        S: 'r,
        A: 'r,
    {
        check_alpha(alpha)?;
        self.update_batch(
            rows.into_iter()
                .map(|(row, target, weight)| (row, alpha * weight, Label::<&Rule>::Return(target))),
            None,
        )
    }

    fn update_batch<'r, 'b, I: 'r, R: DecisionRule<Discrete<S, A>, A> + 'b>(
        &mut self,
        items: impl Iterator<Item = (&'r Transition<Discrete<S, A>, A, f64, I>, f64, Label<&'b R>)>,
        critic: Option<&QTable<S, A>>,
    ) -> Result<Vec<Update>, Error>
    where
        S: 'r,
        A: 'r,
    {
        // Only stage the pairs touched by this batch. The full table can be much larger.
        let mut pending = HashMap::new();
        let mut report = Vec::with_capacity(items.size_hint().0);
        for (row, alpha, label) in items {
            check_alpha(alpha)?;
            let prediction = estimate(self, critic, row, label, |s, a| {
                pending.get(&(s, a)).copied()
            })?;
            let result = blend(prediction, alpha)?;
            pending.insert((&row.observation.state, &row.action), result.after);
            report.push(result);
        }
        for ((s, a), v) in pending {
            self.set(s.clone(), a.clone(), v)?;
        }
        Ok(report)
    }
}

#[cfg(test)]
mod _tests;
