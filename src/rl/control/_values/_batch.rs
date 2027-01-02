//! One scored decision per observation, for labels, replay, and tree leaves.

use super::*;

// Both buffers have already passed the scorer's cardinality check.
// The common single-source case allocates no second buffer.
pub(crate) struct ScoredRoots<A, U> {
    values: Vec<Scores<A, U>>,
    selectors: Vec<Scores<A, U>>,
}

impl<A, U: Utility> ScoredRoots<A, U> {
    pub(super) fn single(values: Vec<Scores<A, U>>) -> Self {
        Self {
            values,
            selectors: Vec::new(),
        }
    }

    pub(super) fn with_critic<S, C>(
        self,
        critics: Vec<Scores<A, U>>,
    ) -> Result<Self, DoubleError<S, C>>
    where
        A: Eq,
    {
        // Reject the entire batch before requesting the first prior.
        let selectors = self.values;
        debug_assert_eq!(selectors.len(), critics.len());
        for (row, (select, critic)) in selectors.iter().zip(&critics).enumerate() {
            if select.player != critic.player
                || !select
                    .values
                    .iter()
                    .map(|(a, _)| a)
                    .eq(critic.values.iter().map(|(a, _)| a))
            {
                return Err(DoubleError::Misaligned { row });
            }
            if !critic.values.iter().all(|(_, q)| root::finite(*q)) {
                return Err(DoubleError::Critic(ValueError::Target(
                    root::Error::NonFinite,
                )));
            }
        }
        Ok(Self {
            values: critics,
            selectors,
        })
    }

    // Release each row after use. The critic owns the output action labels.
    pub(crate) fn into_rows(
        self,
    ) -> impl ExactSizeIterator<Item = (Option<Scores<A, U>>, Scores<A, U>)> {
        let mut selectors = self.selectors.into_iter();
        self.values
            .into_iter()
            .map(move |row| (selectors.next(), row))
    }

    pub(super) fn labels<O>(
        self,
        observations: &[&O],
        rule: &impl DecisionRule<O, A>,
    ) -> Result<PolicyBatch<TrainingTargets<A, U>>, root::Error> {
        let mut policy = Vec::new();
        // A fixed weighting rule on a single source needs no priors or cost buffer.
        if self.values.is_empty() {
            return Ok(PolicyBatch::from(Vec::new()));
        }
        if self.selectors.is_empty()
            && let branch @ root::BranchRule::Weighted(_) = rule.branch_rule()
        {
            return self
                .values
                .into_iter()
                .map(|row| row.into_targets_in(branch, &mut policy))
                .collect::<Result<Vec<_>, _>>()
                .map(PolicyBatch::from);
        }
        let mut weights = Vec::new();
        self.into_rows()
            .zip(observations)
            .map(|((select, critic), &obs)| {
                critic.labels(&mut policy, |row, p| {
                    select
                        .as_ref()
                        .unwrap_or(row)
                        .sweep_with_cost(obs, rule, row, &mut weights, p)
                })
            })
            .collect()
    }

    pub(super) fn estimates<O, E>(
        self,
        queries: &[ActionQuery<'_, O, A>],
        rule: &impl DecisionRule<O, A>,
    ) -> Result<PolicyBatch<ActionEstimate<U>>, ReadError<E>>
    where
        A: Eq,
    {
        let mut scratch = Vec::new();
        self.into_rows()
            .zip(queries)
            .map(|((select, critic), query)| {
                select
                    .as_ref()
                    .unwrap_or(&critic)
                    .read_query(&critic, query, rule, &mut scratch)
            })
            .collect()
    }
}
