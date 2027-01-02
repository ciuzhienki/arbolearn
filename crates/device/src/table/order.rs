//! Reuse a prefix of the fixed prior order for deterministic root searches.

use super::PackedTable;
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Debug)]
struct Row {
    legal: usize,
    ranked: Box<[u32]>,
    complete: bool,
}

type Entry = Mutex<Option<Row>>;

#[derive(Default, Debug)]
pub(super) struct Index(Arc<OnceLock<Box<[Entry]>>>);

impl Index {
    // Value-only snapshots keep the same number of rows, masks, and priors.
    pub(super) fn shared(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

// A copy can be extended while materializing a recurrent model. Keep derived rows local to one table.
impl Clone for Index {
    fn clone(&self) -> Self {
        Self::default()
    }
}

// Input slots are in increasing order. A partial selection must break ties explicitly to preserve the stable first round.
pub(crate) fn shortlist(
    order: &mut Vec<usize>,
    n: usize,
    rank: impl Fn(usize, usize) -> std::cmp::Ordering,
) {
    if order.len() < 32 || n > order.len() / 2 {
        order.sort_by(|&i, &j| rank(i, j));
    } else if !order.is_sorted_by(|&i, &j| !rank(i, j).is_gt()) {
        let cmp = |&i: &usize, &j: &usize| rank(i, j).then(i.cmp(&j));
        order.select_nth_unstable_by(n, cmp);
        order.truncate(n);
        order.sort_unstable_by(cmp);
    }
    order.truncate(n);
}

impl<F: Copy + Into<f64>> PackedTable<F> {
    // The state has been validated. An illegal slot has weight -1, a legal slot with zero prior counts toward support but does not enter the shortlist.
    #[allow(clippy::indexing_slicing)]
    pub(crate) fn priors(&self, state: usize) -> impl Iterator<Item = f64> + '_ {
        self.weights[state * self.actions..(state + 1) * self.actions]
            .iter()
            .copied()
            .map(Into::into)
    }

    // Only for decision states with fixed priors. Hold a lock for this row alone, releasing it before any search. Grow geometrically on repeated requests for larger shortlists.
    #[allow(clippy::indexing_slicing)]
    pub(crate) fn append_ranked(
        &self,
        state: usize,
        n: usize,
        order: &mut Vec<usize>,
        dst: &mut Vec<u32>,
    ) -> usize {
        let rows = self
            .order
            .0
            .get_or_init(|| (0..self.states).map(|_| Entry::default()).collect());
        let mut entry = rows[state]
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(row) = &*entry
            && (row.complete || n <= row.ranked.len())
        {
            dst.extend_from_slice(&row.ranked[..n.min(row.ranked.len())]);
            return row.legal;
        }
        let width = entry.as_ref().map_or(n, |r| n.max(2 * r.ranked.len()));
        let mut legal = 0;
        order.clear();
        for (slot, w) in self.priors(state).enumerate() {
            legal += usize::from(w >= 0.);
            if w > 0. {
                order.push(slot);
            }
        }
        let complete = order.len() <= width;
        let start = state * self.actions;
        let prior = |i: usize| -> f64 { self.weights[start + i].into() };
        shortlist(order, width, |i, j| prior(j).total_cmp(&prior(i)));
        let ranked = order.iter().map(|&i| i as u32).collect::<Box<[_]>>();
        dst.extend_from_slice(&ranked[..n.min(ranked.len())]);
        *entry = Some(Row {
            legal,
            ranked,
            complete,
        });
        legal
    }
}
