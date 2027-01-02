//! Keep the branch estimates needed for action returns alongside a fixed policy.

use super::{Cow, Error, FrozenPolicy, Observation, Row, Utility, root};
use crate::rl::{ActionEstimate, ActionEvaluator, ActionQuery};

#[derive(Clone, Debug)]
enum Evidence<'a, U> {
    Owned(Vec<Option<U>>),
    Visited {
        counts: &'a [u32],
        payoffs: &'a [f64],
    },
}

/// A [`FrozenPolicy`] with a Q for every estimated action. Use as an [`ActionEvaluator`] for Tree Backup and Retrace, including when the recorded action has zero target probability. A query for a missing Q returns [`Error::MissingValue`]. State indices and action IDs work as for [`FrozenPolicy`].
#[derive(Clone, Debug)]
pub struct FrozenActions<'a, U = f64> {
    policy: FrozenPolicy<'static, U>,
    evidence: Evidence<'a, U>,
}

impl<U: Utility> FrozenActions<'static, U> {
    /// Store one row of estimates per decision. The entries in each row must come from a single policy and critic snapshot. Include zero-probability actions if their Q may be needed later. For a repeated action, pool its outcomes before passing it here.
    ///
    /// # Errors
    ///
    /// Rejects empty inputs, duplicate or out-of-range actions, non-finite estimates, inconsistent state values, or an invalid distribution.
    pub fn from_estimates(
        actions: usize,
        estimates: impl IntoIterator<Item = impl IntoIterator<Item = (usize, ActionEstimate<U>)>>,
    ) -> Result<Self, Error> {
        if actions == 0 || U::PLAYERS == 0 {
            return Err(Error::WrongValueCount);
        }
        let mut probabilities = Vec::new();
        let mut values = Vec::new();
        let mut rows = Vec::new();
        for row in estimates {
            let start = probabilities.len();
            let end = start.checked_add(actions).ok_or(Error::WrongValueCount)?;
            probabilities
                .try_reserve(actions)
                .map_err(|_| Error::WrongValueCount)?;
            values
                .try_reserve(actions)
                .map_err(|_| Error::WrongValueCount)?;
            probabilities.resize(end, 0.);
            values.resize(end, None);
            let pi = probabilities
                .get_mut(start..)
                .ok_or(Error::WrongValueCount)?;
            let q = values.get_mut(start..).ok_or(Error::WrongValueCount)?;
            let mut baseline = None;
            for (action, estimate) in row {
                if !root::finite(estimate.value) || !root::finite(estimate.q) {
                    return Err(Error::NonFinite);
                }
                if baseline
                    .replace(estimate.value)
                    .is_some_and(|v| v != estimate.value)
                {
                    return Err(Error::WrongValueCount);
                }
                if q.get_mut(action)
                    .ok_or(Error::IllegalAction)?
                    .replace(estimate.q)
                    .is_some()
                {
                    return Err(Error::DuplicateAction);
                }
                *pi.get_mut(action).ok_or(Error::IllegalAction)? = estimate.probability;
            }
            let value = baseline.ok_or(Error::NoActions)?;
            root::decision_mass(pi.iter().copied()).map_err(|_| Error::InvalidProbability)?;
            rows.push(Some(Row::new(pi, value)?));
        }
        if rows.is_empty() {
            return Err(Error::WrongValueCount);
        }
        Ok(Self {
            policy: FrozenPolicy {
                actions,
                probabilities: Cow::Owned(probabilities),
                eligible: None,
                rows,
                selection: root::Selection::Sample,
                costs: Cow::Borrowed(&[]),
            },
            evidence: Evidence::Owned(values),
        })
    }
}

impl<'a, U: Utility> FrozenActions<'a, U> {
    /// Apply a root rule once to a batch of visit counts `[B, A]` and payoffs `[B, A, P]`. The batch has one actor index per decision. The two input matrices stay borrowed. The resulting policy and its baseline use only visited actions. Padding for other actions is ignored.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions, players, rules, or rows without visits. Each visited payoff must be representable by `U`.
    pub fn from_visited(
        actions: usize,
        actors: &[u32],
        counts: &'a [u32],
        payoffs: &'a [f64],
        rule: root::Rule,
    ) -> Result<Self, Error> {
        Self::from_branches(actions, actors, counts, payoffs, rule.into(), &[])
    }

    /// As [`Self::from_visited`] with an explicit prior per slot. Unvisited
    /// slots are excluded before normalizing the prior. Keeps the charge
    /// of a soft or transfer value when replaying state returns.
    ///
    /// # Errors
    ///
    /// Also rejects invalid prior weights on visited slots, an empty
    /// conditioned prior, and an objective incompatible with `U`.
    pub fn from_visited_prior(
        actions: usize,
        actors: &[u32],
        counts: &'a [u32],
        payoffs: &'a [f64],
        priors: &[f64],
        update: impl Into<root::PriorUpdate>,
    ) -> Result<Self, Error> {
        let update = update.into();
        if priors.len() != counts.len() {
            return Err(Error::WrongValueCount);
        }
        Self::from_branches(actions, actors, counts, payoffs, update.into(), priors)
    }

    fn from_branches(
        actions: usize,
        actors: &[u32],
        counts: &'a [u32],
        payoffs: &'a [f64],
        rule: root::BranchRule,
        priors: &[f64],
    ) -> Result<Self, Error> {
        let width = usize::from(U::PLAYERS);
        if width == 0
            || actions == 0
            || actors.is_empty()
            || actors.len().checked_mul(actions) != Some(counts.len())
            || counts.len().checked_mul(width) != Some(payoffs.len())
        {
            return Err(Error::WrongValueCount);
        }
        rule.check_for::<U>()?;
        let mut probabilities = vec![0.; counts.len()];
        let mut rows = Vec::with_capacity(actors.len());
        let mut value = vec![0.; width];
        let mut costs = Vec::new();
        let mut priors = priors.chunks_exact(actions);
        let slots = counts
            .chunks_exact(actions)
            .zip(payoffs.chunks_exact(actions * width));
        for ((ns, scores), (&actor, pi)) in
            slots.zip(actors.iter().zip(probabilities.chunks_exact_mut(actions)))
        {
            if actor >= u32::from(U::PLAYERS) {
                return Err(Error::WrongValueCount);
            }
            // A valid aggregate alone does not guarantee that the Q of each recorded action can be represented.
            for (&n, q) in ns.iter().zip(scores.chunks_exact(width)) {
                if n != 0 {
                    root::read_payoff::<U>(q)?;
                }
            }
            match rule {
                root::BranchRule::Weighted(rule) => {
                    rule.write_visited_targets(actor as usize, scores, ns, pi, &mut value)?
                }
                root::BranchRule::Prior(update) => {
                    let weights = priors.next().ok_or(Error::WrongValueCount)?;
                    let cost = update.write_visited_with_cost(
                        actor as usize,
                        scores,
                        ns,
                        weights,
                        pi,
                        &mut value,
                    )?;
                    if !cost.is_zero() {
                        costs.resize(rows.len(), root::PolicyCost::default());
                        costs.push(cost);
                    }
                }
            }
            rows.push(Some(Row::new(pi, root::read_payoff(&value)?)?));
        }
        Ok(Self {
            policy: FrozenPolicy {
                actions,
                probabilities: Cow::Owned(probabilities),
                eligible: None,
                rows,
                selection: root::Selection::Sample,
                costs: Cow::Owned(costs),
            },
            evidence: Evidence::Visited { counts, payoffs },
        })
    }

    /// Discard any KL objective and choose the first maximum of each dense policy and set its state estimate to the Q of that action. This is the expectation under deterministic execution. Keep all Q values, including those for off-policy actions. The original support must remain legal.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingValue`] if the chosen action lacks a Q.
    pub fn into_mode(mut self) -> Result<Self, Error> {
        for i in 0..self.policy.rows.len() {
            let row = self
                .policy
                .rows
                .get(i)
                .and_then(Option::as_ref)
                .ok_or(Error::WrongValueCount)?;
            let q = self.q(i * self.policy.actions + row.scale.peak.0)?;
            self.policy
                .rows
                .get_mut(i)
                .and_then(Option::as_mut)
                .ok_or(Error::WrongValueCount)?
                .value = q;
        }
        self.policy.selection = root::Selection::Mode;
        self.policy.costs = Cow::Borrowed(&[]);
        Ok(self)
    }

    /// Borrow just the state policy, allowing V-trace on actions without
    /// a Q. The action estimates remain available for other queries.
    #[must_use]
    pub fn as_policy(&self) -> &FrozenPolicy<'static, U> {
        &self.policy
    }

    /// Discard the action estimates and keep the sampling policy and baselines. This also permits V-trace on legal actions without a Q.
    #[must_use]
    pub fn into_policy(self) -> FrozenPolicy<'static, U> {
        self.policy
    }

    fn q(&self, slot: usize) -> Result<U, Error> {
        match &self.evidence {
            Evidence::Owned(values) => values
                .get(slot)
                .copied()
                .flatten()
                .ok_or(Error::MissingValue),
            Evidence::Visited { counts, payoffs } => {
                if counts.get(slot).copied().unwrap_or_default() == 0 {
                    return Err(Error::MissingValue);
                }
                let width = usize::from(U::PLAYERS);
                let offset = slot * width;
                let vector = payoffs
                    .get(offset..offset + width)
                    .ok_or(Error::WrongValueCount)?;
                Ok(root::read_payoff(vector)?)
            }
        }
    }
}

impl<U: Utility> ActionEvaluator<Observation, usize, U> for FrozenActions<'_, U> {
    type Error = Error;

    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, Observation, usize>],
    ) -> Result<Vec<ActionEstimate<U>>, Error> {
        queries
            .iter()
            .map(|query| {
                let estimate = self.policy.estimate(query)?;
                let Some(&a) = query.action else {
                    return Ok(ActionEstimate::bootstrap(estimate.value));
                };
                let slot = query.observation.state * self.policy.actions + a;
                Ok(ActionEstimate {
                    value: estimate.value,
                    q: self.q(slot)?,
                    probability: estimate.probability,
                })
            })
            .collect()
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, Observation, usize>],
    ) -> Result<crate::rl::PolicyBatch<ActionEstimate<U>>, Error> {
        let estimates = self.evaluate_actions(queries)?;
        Ok(self.policy.costs_for(queries, estimates))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::PolicyEvaluator;
    use crate::utility::{GeneralSum, ZeroSum};
    use root::Rule;

    #[test]
    fn executing_the_mode_uses_its_own_q_and_retains_all_alternatives() {
        use crate::rl::Policy;
        use crate::rng::Rng;
        let mut frozen = FrozenActions::<f64>::from_visited(
            3,
            &[0, 0],
            &[1, 2, 2, 1, 1, 4],
            &[4., 7., 8., 0., -3., 5.],
            Rule::Visits,
        )
        .unwrap()
        .into_mode()
        .unwrap();
        let a = Observation::new(0, [2, 1, 0]);
        let b = Observation::new(1, [1, 2, 0]);
        let queries = [
            ActionQuery {
                seed: 0,
                observation: &a,
                action: Some(&2),
            },
            ActionQuery {
                seed: 0,
                observation: &a,
                action: Some(&1),
            },
            ActionQuery {
                seed: 0,
                observation: &b,
                action: None,
            },
        ];
        assert_eq!(
            frozen.evaluate_actions(&queries).unwrap(),
            [
                ActionEstimate {
                    value: 7.,
                    q: 8.,
                    probability: 0.
                },
                ActionEstimate {
                    value: 7.,
                    q: 7.,
                    probability: 1.
                },
                ActionEstimate::bootstrap(5.),
            ]
        );
        let mut actor = frozen.into_policy();
        let mut rng = Rng::new(7);
        assert_eq!(actor.act(&a, &mut rng).unwrap().action, 1);
        assert_eq!(actor.act(&b, &mut rng).unwrap().action, 2);
        assert_eq!(rng, Rng::new(7));
    }

    #[test]
    fn repeated_queries_keep_zero_mass_distinct_from_unestimated_actions() {
        let obs = Observation::new(0, [1, 2, 0]);
        let request = |action| ActionQuery {
            seed: 90,
            observation: &obs,
            action,
        };
        let expected = [
            ActionEstimate {
                value: 2.,
                q: 2.,
                probability: 1.,
            },
            ActionEstimate {
                value: 2.,
                q: -3.,
                probability: 0.,
            },
            ActionEstimate::bootstrap(2.),
        ];
        let a = &1;
        let b = &0;
        let c = &2;
        let mut owned =
            FrozenActions::from_estimates(3, [[(0, expected[1]), (1, expected[0])]]).unwrap();
        let mut visited =
            FrozenActions::from_visited(3, &[0], &[1, 2, 0], &[-3., 2., f64::NAN], Rule::GREEDY)
                .unwrap();
        let batch = [request(Some(a)), request(Some(b)), request(None)];
        for teacher in [&mut owned, &mut visited] {
            assert_eq!(teacher.evaluate_actions(&batch).unwrap(), expected);
            assert_eq!(
                teacher.evaluate_actions(&[request(Some(c))]),
                Err(Error::MissingValue)
            );
            assert_eq!(teacher.evaluate_actions(&batch).unwrap(), expected);
        }
        assert_eq!(
            owned
                .into_policy()
                .evaluate_policy(&[request(Some(c))])
                .unwrap()[0]
                .probability,
            0.
        );
    }

    #[test]
    fn visit_backups_use_the_actor_in_each_row_and_keep_every_payoff() {
        let q = [2., -2., 1., -1., 2., -2., 1., -1.];
        let counts = [2; 4];
        let obs = [Observation::new(0, [0, 1]), Observation::new(1, [1, 0])];
        let queries = obs.each_ref().map(|observation| ActionQuery {
            seed: 0,
            observation,
            action: Some(&0),
        });
        let mut teacher =
            FrozenActions::<ZeroSum>::from_visited(2, &[0, 1], &counts, &q, Rule::GREEDY).unwrap();
        assert_eq!(
            teacher.evaluate_actions(&queries).unwrap(),
            [
                ActionEstimate {
                    value: ZeroSum(2.),
                    q: ZeroSum(2.),
                    probability: 1.
                },
                ActionEstimate {
                    value: ZeroSum(1.),
                    q: ZeroSum(2.),
                    probability: 0.
                },
            ]
        );
        // Opposite violations cancel in the mean. The individual actions are still inconsistent.
        let bad = [1., 2., -1., -2.];
        assert!(
            FrozenActions::<ZeroSum>::from_visited(2, &[0], &[1, 1], &bad, Rule::Visits).is_err()
        );
        assert!(
            FrozenActions::<GeneralSum<2>>::from_visited(2, &[0], &[1, 1], &bad, Rule::Visits)
                .is_ok()
        );
    }

    #[test]
    fn inconsistent_action_records_cannot_create_a_teacher() {
        let x = ActionEstimate {
            value: 1.,
            q: 1.,
            probability: 1.,
        };
        let extra = ActionEstimate {
            probability: 0.,
            ..x
        };
        let bad = |n, row| FrozenActions::from_estimates(n, [row]).unwrap_err();
        assert_eq!(bad(0, vec![(0, x)]), Error::WrongValueCount);
        assert_eq!(bad(usize::MAX, vec![(0, x)]), Error::WrongValueCount);
        assert_eq!(bad(2, vec![]), Error::NoActions);
        assert_eq!(bad(2, vec![(2, x)]), Error::IllegalAction);
        assert_eq!(bad(2, vec![(0, x), (0, extra)]), Error::DuplicateAction);
        assert_eq!(bad(2, vec![(0, x), (1, x)]), Error::InvalidProbability);
        assert_eq!(
            bad(2, vec![(0, x), (1, ActionEstimate { value: 2., ..extra })]),
            Error::WrongValueCount
        );
        assert_eq!(
            bad(
                1,
                vec![(
                    0,
                    ActionEstimate {
                        q: f64::INFINITY,
                        ..x
                    }
                )]
            ),
            Error::NonFinite
        );
        let invalid = |a, p: &[u32], n: &[u32], q: &[f64]| {
            FrozenActions::<f64>::from_visited(a, p, n, q, Rule::Visits).is_err()
        };
        assert!(invalid(0, &[], &[], &[]));
        assert!(invalid(1, &[], &[], &[]));
        assert!(invalid(2, &[0], &[1], &[2.]));
        assert!(invalid(1, &[0], &[0], &[2.]));
        assert!(invalid(1, &[1], &[1], &[2.]));
        assert!(invalid(1, &[0], &[1], &[]));
        assert!(invalid(1, &[0], &[1], &[f64::NAN]));
        assert!(invalid(usize::MAX, &[0, 0], &[], &[]));
    }
}
