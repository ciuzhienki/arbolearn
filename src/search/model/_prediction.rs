//! Outputs of initial inference and of recurrent inference.

use super::super::_store::{Kind, Store};
use super::super::Error;
use crate::game::{Player, Utility};
use crate::utility::Backup;

/// A model prediction in player coordinates. Each decision or chance node owns one handle to a latent state in the evaluator.
#[derive(Clone, Debug, PartialEq)]
pub enum Prediction<H, A, U> {
    /// The predicted actions and their policy weights, one per action. The weights follow the same convention as [`crate::search::Evaluation`].
    Decision {
        handle: H,
        player: Player,
        value: U,
        actions: Vec<A>,
        priors: Vec<f32>,
    },
    /// An afterstate value and the predicted distribution of enumerable outcomes. Weights need not sum to one.
    Chance {
        handle: H,
        value: U,
        outcomes: Vec<(A, f64)>,
    },
    /// The model predicts no further moves. This ends the line without proving anything about the real environment.
    Terminal(U),
}

/// The response to recurrent inference on a parent handle and an action. The value backed up through the edge is `reward + discount * V(child)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition<H, A, U> {
    pub reward: U,
    /// A finite number from zero to one, independent of which player moves next.
    pub discount: f64,
    pub child: Prediction<H, A, U>,
}

impl<H, A, U> Prediction<H, A, U> {
    pub(super) fn kind(&self) -> Kind {
        match self {
            Self::Decision { .. } => Kind::Decision,
            Self::Chance { .. } => Kind::Chance,
            Self::Terminal(_) => Kind::Terminal,
        }
    }

    /// Borrow the model handle for a decision or afterstate.
    pub fn handle(&self) -> Option<&H> {
        match self {
            Self::Decision { handle, .. } | Self::Chance { handle, .. } => Some(handle),
            Self::Terminal(_) => None,
        }
    }
}

impl<H, A, U: Copy> Prediction<H, A, U> {
    /// The value before any additional visits, in the same coordinates as edge rewards.
    pub fn value(&self) -> U {
        match self {
            Self::Decision { value, .. } | Self::Chance { value, .. } | Self::Terminal(value) => {
                *value
            }
        }
    }
}

impl<H, A, U: Utility> Transition<H, A, U> {
    /// The immediate reward and effective discount of this simulated step.
    pub fn backup(&self) -> Backup<U> {
        Backup {
            reward: self.reward,
            discount: self.discount,
        }
    }

    /// Back up the prediction once, before further search below this edge.
    /// Assumes a valid model response. A chance child contributes its afterstate estimate.
    pub fn action_value(&self) -> U {
        self.backup().apply(self.child.value())
    }
}

fn finite<U: Utility>(value: U) -> Result<(), Error> {
    if crate::root::finite(value) {
        Ok(())
    } else {
        Err(Error::NonFiniteValue)
    }
}

fn distinct<A: Eq>(actions: impl Iterator<Item = A> + Clone) -> Result<(), Error> {
    for (index, a) in actions.clone().enumerate() {
        if actions.clone().take(index).any(|b| b == a) {
            return Err(Error::DuplicateAction);
        }
    }
    Ok(())
}

type Check<T> = fn(&[T]) -> Result<(), Error>;

/// Choose once per search. The common path still works for actions that only implement equality.
#[derive(Debug)]
pub(super) struct Validator<A> {
    actions: Check<A>,
    outcomes: Check<(A, f64)>,
    value_only_cutoffs: bool,
}

impl<A: Copy + Eq> Validator<A> {
    pub(super) fn equality() -> Self {
        Self {
            actions: |xs| distinct(xs.iter()),
            outcomes: |xs| distinct(xs.iter().map(|(a, _)| a)),
            value_only_cutoffs: false,
        }
    }

    pub(super) fn ordered() -> Self
    where
        A: Ord,
    {
        Self {
            actions: |xs| ordered(xs.iter().copied()),
            outcomes: |xs| ordered(xs.iter().map(|&(a, _)| a)),
            value_only_cutoffs: false,
        }
    }
}

#[cfg(feature = "rl")]
impl<H: Clone, A: Copy + Ord + std::fmt::Debug, U: Utility> super::ModelSearch<H, A, U> {
    // Fixed proposal menus may omit actions and priors together at a verified horizon. Validate the root under the ordinary rules first.
    pub(crate) fn new_ordered_value_cutoffs(
        root: &Prediction<H, A, U>,
        config: super::Config,
    ) -> Result<Self, Error> {
        let mut tree = Self::new_ordered(root, config)?;
        tree.validator.value_only_cutoffs = true;
        Ok(tree)
    }
}

fn ordered<A: Ord>(actions: impl Iterator<Item = A> + Clone) -> Result<(), Error> {
    if actions.clone().is_sorted_by(|a, b| a < b) || crate::_slots::distinct_unsorted(actions) {
        Ok(())
    } else {
        Err(Error::DuplicateAction)
    }
}

impl<H, A: Copy + Eq, U: Utility> Transition<H, A, U> {
    /// Validate the prediction and the first return through this edge.
    ///
    /// # Errors
    ///
    /// Rejects malformed weights, action sets, player indices, numeric data, or an overflowing return.
    pub fn check(&self) -> Result<(), Error> {
        self.check_with(&Validator::equality())
    }

    /// Same checks as [`Self::check`] using the action ordering to find duplicates. Already sorted slots need a single pass. Unsorted slots keep their original order.
    ///
    /// # Errors
    ///
    /// Reports the same malformed predictions as [`Self::check`].
    pub fn check_ordered(&self) -> Result<(), Error>
    where
        A: Ord,
    {
        self.check_with(&Validator::ordered())
    }

    fn check_with(&self, validator: &Validator<A>) -> Result<(), Error> {
        if self.validate(validator, false)? {
            finite(self.action_value())?;
        }
        Ok(())
    }

    // The reward of a pending root is discarded, so validate the raw fields separately from the return through a real incoming edge.
    pub(super) fn validate(
        &self,
        validator: &Validator<A>,
        at_cutoff: bool,
    ) -> Result<bool, Error> {
        let guard = self
            .backup()
            .check_edge_range(Error::InvalidDiscount, Error::NonFiniteValue)?;
        self.child.validate(validator, at_cutoff)?;
        Ok(guard)
    }

    // Only extreme rewards need a second walk. Check every intermediate return. Include edges below zero discounts and above afterstates.
    #[cold]
    pub(super) fn check_path(
        &self,
        store: &Store<A, U>,
        ancestors: &[(u32, u32)],
    ) -> Result<(), Error> {
        let mut value = self.action_value();
        finite(value)?;
        if !store.guard_returns {
            return Ok(());
        }
        for &(node, edge) in ancestors.iter().rev() {
            let i = store.stat(node, edge).ok_or(Error::UnknownToken)?;
            value = store.through(i, value);
            finite(value)?;
        }
        Ok(())
    }
}

impl<H, A: Copy + Eq, U: Utility> Prediction<H, A, U> {
    /// Validate this prediction with the same checks as [`super::ModelSearch`].
    ///
    /// # Errors
    ///
    /// Rejects malformed weights, action sets, player indices, and numeric data.
    pub fn check(&self) -> Result<(), Error> {
        self.validate(&Validator::equality(), false)
    }

    /// Same checks as [`Self::check`] using the action ordering to find duplicates. Already sorted slots need a single pass. Unsorted slots keep their original order.
    ///
    /// # Errors
    ///
    /// Reports the same malformed predictions as [`Self::check`].
    pub fn check_ordered(&self) -> Result<(), Error>
    where
        A: Ord,
    {
        self.validate(&Validator::ordered(), false)
    }

    pub(super) fn validate(&self, validator: &Validator<A>, at_cutoff: bool) -> Result<(), Error> {
        match self {
            Self::Decision {
                player,
                value,
                actions,
                priors,
                ..
            } => {
                if *player >= U::PLAYERS {
                    return Err(Error::InvalidPlayer);
                }
                if actions.len() != priors.len()
                    || (actions.is_empty() && !(validator.value_only_cutoffs && at_cutoff))
                {
                    return Err(Error::PriorCount);
                }
                if !priors.iter().all(|p| p.is_finite()) {
                    return Err(Error::NonFinitePrior);
                }
                finite(*value)?;
                (validator.actions)(actions)
            }
            Self::Chance {
                value, outcomes, ..
            } => {
                if !outcomes.iter().any(|&(_, p)| p > 0.0)
                    || outcomes.iter().any(|&(_, p)| !p.is_finite() || p < 0.0)
                {
                    return Err(Error::InvalidProbability);
                }
                finite(*value)?;
                (validator.outcomes)(outcomes)
            }
            Self::Terminal(value) => finite(*value),
        }
    }

    /// Installs a validated prediction into a fresh, empty node.
    pub(super) fn install(&self, store: &mut Store<A, U>, leaf: u32) -> Option<H>
    where
        H: Clone,
    {
        match self {
            Self::Decision {
                handle,
                player,
                value,
                actions,
                priors,
            } => {
                store.node_mut(leaf)?.player = *player;
                store.evaluate(leaf, *value, actions, priors);
                Some(handle.clone())
            }
            Self::Chance {
                handle,
                value,
                outcomes,
            } => {
                store.set_outcomes(leaf, outcomes, true);
                store.evaluate_chance(leaf, *value);
                Some(handle.clone())
            }
            Self::Terminal(value) => {
                store.node_mut(leaf)?.end_prediction(*value, Kind::Terminal);
                None
            }
        }
    }
}

#[cfg(all(test, feature = "rl"))]
mod tests {
    use super::*;
    use crate::model::ModelSearch;
    use crate::search::{Config, Spec};
    use std::num::NonZeroU32;

    fn decision(handle: u8, value: f64, width: u8) -> Prediction<u8, u8, f64> {
        Prediction::Decision {
            handle,
            player: 0,
            value,
            actions: (0..width).collect(),
            priors: vec![1.; usize::from(width)],
        }
    }

    #[test]
    fn only_an_opted_in_leaf_at_the_actual_horizon_can_omit_its_menu() {
        let root = decision(0, 0., 2);
        let edge = Transition {
            reward: 1.,
            discount: 0.5,
            child: decision(1, 4., 0),
        };
        assert_eq!(edge.child.check(), Err(Error::PriorCount));
        assert_eq!(edge.child.check_ordered(), Err(Error::PriorCount));
        assert_eq!(edge.check(), Err(Error::PriorCount));
        assert_eq!(edge.check_ordered(), Err(Error::PriorCount));
        assert!(matches!(
            ModelSearch::new_ordered_value_cutoffs(&edge.child, Config::default()),
            Err(Error::PriorCount)
        ));
        for (opt_in, limit) in [(false, 1), (true, 2), (true, 1)] {
            let mut tree = if opt_in {
                ModelSearch::new_ordered_value_cutoffs(&root, Config::default())
            } else {
                ModelSearch::new_ordered(&root, Config::default())
            }
            .unwrap();
            tree.set_initial_horizon(NonZeroU32::new(limit).unwrap());
            tree.begin(Spec::halving(8)).unwrap();
            let mut pending = Vec::new();
            tree.step(8, &mut pending);
            assert_eq!(pending.len(), 2);
            let (a, b) = (pending[0].token, pending[1].token);
            let mut full = edge.clone();
            full.child = decision(2, 4., 2);
            if !opt_in || limit > 1 {
                assert_eq!(tree.resolve(a, &edge), Err(Error::PriorCount));
                let failure = tree.resolve_batch(&[(a, &full), (b, &edge)]).unwrap_err();
                assert_eq!((failure.index, failure.error), (1, Error::PriorCount));
                assert_eq!(tree.pending_requests(), 2);
                assert!(tree.take_released().is_empty());
                tree.resolve_batch(&[(a, &full), (b, &full)]).unwrap();
                continue;
            }
            let mut invalid = edge.clone();
            if let Prediction::Decision { player, .. } = &mut invalid.child {
                *player = 1;
            }
            assert_eq!(tree.resolve(a, &invalid), Err(Error::InvalidPlayer));
            invalid.child = decision(1, f64::NAN, 0);
            assert_eq!(tree.resolve(a, &invalid), Err(Error::NonFiniteValue));
            invalid.child = decision(1, f64::MAX, 0);
            invalid.reward = f64::MAX;
            let failure = tree
                .resolve_batch(&[(a, &edge), (b, &invalid)])
                .unwrap_err();
            assert_eq!((failure.index, failure.error), (1, Error::NonFiniteValue));
            assert_eq!(tree.pending_requests(), 2);
            assert!(tree.take_released().is_empty());
            tree.resolve_batch(&[(a, &edge), (b, &full)]).unwrap();
            assert_eq!(tree.take_released(), [1, 2]);
            for branch in tree.outcome().root_node().edges() {
                assert_eq!(branch.value(), Some(3.));
                let child = branch.child.unwrap();
                assert!(child.bootstrapped());
                assert_eq!(child.evaluation(), Some(4.));
            }
        }
    }
}
