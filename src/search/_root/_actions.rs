//! Optional ordered set operations for wide action lists.

use crate::game::Game;
use crate::search::{Config, Environment, Search};
use std::borrow::Cow;

// Avoid sorting and allocating temporary buffers for small sets.
const SMALL: usize = 128;

/// Select operations once per search so that comparisons inside sorting and binary search can be inlined for the actual action type.
#[derive(Clone, Copy, Debug)]
pub(in crate::search) struct ActionOrder<A> {
    same_set: fn(&[A], &[A]) -> bool,
    prepare: fn(&mut Vec<A>),
    contains: fn(&[A], &A) -> bool,
}

impl<A: Copy + Ord> ActionOrder<A> {
    pub(in crate::search) fn new() -> Self {
        Self {
            same_set: |legal, supplied| sorted(legal) == sorted(supplied),
            prepare: |list| {
                list.sort_unstable();
                list.dedup();
            },
            contains: |list, a| list.binary_search(a).is_ok(),
        }
    }
}

impl<G: Game> Search<G> {
    /// Creates a search like [`Self::new`] with faster set checks for actions that implement [`Ord`].
    ///
    /// An evaluator that returns the legal list in a different order needs at most O(n log n) comparisons and O(n) scratch space. By default tied priors keep the supplied order. Identical lists still take a single pass. The same ordering also enables binary search in the root exclusions.
    pub fn new_ordered(root: G, config: Config) -> Self
    where
        G::Action: Ord,
    {
        Self::initialize(root, config, Some(ActionOrder::new()), None)
    }
}

fn sorted<A: Copy + Ord>(actions: &[A]) -> Cow<'_, [A]> {
    if actions.is_sorted() {
        return Cow::Borrowed(actions);
    }
    let mut copy = actions.to_vec();
    copy.sort_unstable();
    Cow::Owned(copy)
}

impl<G: Environment> Search<G> {
    /// A rules engine lists each action once. Match directly before comparing sets.
    pub(crate) fn same_actions(&self, legal: &[G::Action], supplied: &[G::Action]) -> bool {
        if legal.len() != supplied.len() {
            return false;
        }
        if legal == supplied {
            return true;
        }
        if legal.len() > SMALL
            && let Some(order) = self.action_order
        {
            return (order.same_set)(legal, supplied);
        }
        legal.iter().all(|a| supplied.contains(a))
    }

    /// The search owns the list. Sorting once speeds up later checks after an evaluation reorders the actions.
    pub(in crate::search) fn prepare_exclusions(&self, list: &mut Vec<G::Action>) {
        if list.len() > SMALL
            && let Some(order) = self.action_order
        {
            (order.prepare)(list);
        }
    }

    /// Small lists also handle duplicates removed from an initially large list.
    pub(super) fn forbidden(&self, action: G::Action) -> bool {
        let list = &self.spec.exclude;
        if list.is_empty() {
            return false;
        }
        if list.len() > SMALL
            && let Some(order) = self.action_order
        {
            return (order.contains)(list, &action);
        }
        list.contains(&action)
    }
}
