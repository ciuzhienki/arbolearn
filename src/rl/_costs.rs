//! Optional per-decision costs for state-return estimators.

use crate::root::PolicyCost;

/// State estimates with any KL costs included in their values. Collect
/// `(estimate, cost)` pairs, or convert a vector if every cost is zero.
/// An unregularized evaluator keeps its original prediction buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyBatch<E> {
    estimates: Vec<E>,
    costs: Vec<PolicyCost>,
}

impl<E> PolicyBatch<E> {
    /// Number of estimates in input order.
    pub fn len(&self) -> usize {
        self.estimates.len()
    }

    /// Whether the batch is empty.
    pub fn is_empty(&self) -> bool {
        self.estimates.is_empty()
    }

    /// Borrow every estimate in input order without detaching its costs.
    pub fn estimates(&self) -> &[E] {
        &self.estimates
    }

    /// Retain the original prediction buffer for action-based returns.
    pub fn into_estimates(self) -> Vec<E> {
        self.estimates
    }

    /// Transform estimates without rebuilding the cost buffer. The callback
    /// receives the zero-based row, its estimate and its original cost.
    /// The output keeps the same costs in the same order.
    ///
    /// # Errors
    ///
    /// Stops at the first error returned by `map`.
    pub fn try_map<T, Err>(
        self,
        mut map: impl FnMut(usize, E, PolicyCost) -> Result<T, Err>,
    ) -> Result<PolicyBatch<T>, Err> {
        Ok(PolicyBatch {
            estimates: self
                .estimates
                .into_iter()
                .enumerate()
                .map(|(i, e)| map(i, e, self.costs.get(i).copied().unwrap_or_default()))
                .collect::<Result<_, _>>()?,
            costs: self.costs,
        })
    }

    // Internal representation omits trailing zero charges.
    pub(super) fn into_parts(self) -> (Vec<E>, Vec<PolicyCost>) {
        (self.estimates, self.costs)
    }

    // Leaf evaluators can omit the column entirely. Reject a partial
    // reply before the actor draws a single action.
    #[cfg(feature = "search")]
    pub(super) fn from_columns(estimates: Vec<E>, costs: Vec<PolicyCost>) -> Option<Self> {
        (costs.is_empty() || costs.len() == estimates.len()).then_some(Self { estimates, costs })
    }

    // Attach charges to an existing buffer after validating the lookup.
    pub(super) fn attach(&mut self, costs: impl ExactSizeIterator<Item = PolicyCost>) {
        debug_assert_eq!(self.len(), costs.len());
        for (i, cost) in costs.enumerate() {
            if !cost.is_zero() {
                self.costs.resize(i, PolicyCost::default());
                self.costs.push(cost);
            }
        }
    }

    /// Include the current decision cost in the same order as the queries.
    pub fn into_rows(self) -> impl ExactSizeIterator<Item = (E, PolicyCost)> {
        let costs = self.costs;
        self.estimates
            .into_iter()
            .enumerate()
            .map(move |(i, e)| (e, costs.get(i).copied().unwrap_or_default()))
    }
}

impl<E> From<Vec<E>> for PolicyBatch<E> {
    fn from(estimates: Vec<E>) -> Self {
        Self {
            estimates,
            costs: Vec::new(),
        }
    }
}

impl<E> FromIterator<(E, PolicyCost)> for PolicyBatch<E> {
    fn from_iter<T: IntoIterator<Item = (E, PolicyCost)>>(iter: T) -> Self {
        let iter = iter.into_iter();
        let mut estimates = Vec::with_capacity(iter.size_hint().0);
        let mut costs = Vec::new();
        for (e, cost) in iter {
            if !cost.is_zero() {
                // Vec reports usize::MAX capacity for a zero-sized estimate.
                if costs.is_empty() && size_of::<E>() != 0 {
                    costs.reserve(estimates.capacity());
                }
                costs.resize(estimates.len(), PolicyCost::default());
                costs.push(cost);
            }
            estimates.push(e);
        }
        Self { estimates, costs }
    }
}

#[test]
fn zero_sized_estimates_keep_sparse_charges() {
    let price = PolicyCost::from_units(0, crate::root::PriorValue::Soft, 0.25, false).unwrap();
    let free = PolicyCost::default();
    let rows = [((), free), ((), price), ((), free)];
    let batch: PolicyBatch<()> = rows.into_iter().collect();
    assert!(batch.into_rows().eq(rows));
}
