//! Validated encoder, dynamics and prediction dimensions.

use super::{Error, Utility};
use std::{marker::PhantomData, ops::Range};

/// Columns of the shared linear prediction layer. The scalar layout
/// ends at `continuation` and has empty actor and legality ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Heads {
    pub policy: Range<usize>,
    pub value: Range<usize>,
    /// One row per action, with a coordinate for each player.
    pub reward: Range<usize>,
    pub continuation: Range<usize>,
    pub actor: Range<usize>,
    pub legal: Range<usize>,
}

/// Validated layer dimensions, shared by training and inference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape<U = f64> {
    pub(super) features: usize,
    pub(super) hidden: usize,
    pub(super) actions: usize,
    pub(super) gated: bool,
    utility: PhantomData<fn() -> U>,
}

// No utility values are stored in a dimension descriptor.
impl<U: Utility> Eq for Shape<U> {}

impl Shape {
    /// # Errors
    ///
    /// Rejects zero widths and dimensions that cannot index the parameter vector.
    pub fn new(features: usize, hidden: usize, actions: usize) -> Result<Self, Error> {
        Self::build(features, hidden, actions, false)
    }

    /// Learn one update gate per coordinate in the real observation encoder. The first half of the encoder output gives the tanh candidate. The second gives logits for replacing the previous state, with a bias of -1 before the sigmoid.
    ///
    /// # Errors
    ///
    /// Checks the layer sizes as in [`Self::new`].
    pub fn gated(features: usize, hidden: usize, actions: usize) -> Result<Self, Error> {
        Self::build(features, hidden, actions, true)
    }

    /// Retain the encoder size and gate, with utility coordinates in
    /// fixed player order. A multiplayer encoder also sees the observed
    /// actor. The imagined states predict their own actor and legal set.
    ///
    /// # Errors
    ///
    /// Rejects an empty player set or an oversized parameter layout.
    pub fn with_utility<U: Utility>(self) -> Result<Shape<U>, Error> {
        Shape::build(self.features, self.hidden, self.actions, self.gated)
    }
}

impl<U: Utility> Shape<U> {
    fn build(features: usize, hidden: usize, actions: usize, gated: bool) -> Result<Self, Error> {
        if [features, hidden, actions]
            .into_iter()
            .any(|n| n == 0 || n > i32::MAX as usize)
        {
            return Err(Error::Dimensions);
        }
        if U::PLAYERS == 0 {
            return Err(Error::Dimensions);
        }
        let shape = Self {
            features,
            hidden,
            actions,
            gated,
            utility: PhantomData,
        };
        // Compute in wide arithmetic before forming any platform-sized
        // ranges, including on 32-bit hosts.
        let (f, h, a) = (features as u128, hidden as u128, actions as u128);
        let p = u128::from(U::PLAYERS);
        let actor = if p > 1 { p } else { 0 };
        let legal = if p > 1 { a } else { 0 };
        let output = 2 * a + p + p * a + actor + legal;
        let count = (h + f + a + p + actor + 1) * h * (1 + u128::from(gated))
            + (h + a + 1) * h
            + (h + 1) * output;
        if count > i32::MAX as u128 || count > isize::MAX as u128 / 4 {
            return Err(Error::Dimensions);
        }
        Ok(shape)
    }

    /// Output ranges in slot and player order.
    pub fn heads(self) -> Heads {
        let a = self.actions;
        let p = usize::from(U::PLAYERS);
        let mut offset = 0;
        let mut take = |count| {
            let start = offset;
            offset += count;
            start..offset
        };
        Heads {
            policy: take(a),
            value: take(p),
            reward: take(a * p),
            continuation: take(a),
            actor: take(if p > 1 { p } else { 0 }),
            legal: take(if p > 1 { a } else { 0 }),
        }
    }

    pub fn has_gate(self) -> bool {
        self.gated
    }

    pub fn features(self) -> usize {
        self.features
    }
    pub fn hidden(self) -> usize {
        self.hidden
    }
    pub fn actions(self) -> usize {
        self.actions
    }

    /// Input and output widths for the encoder, dynamics, and prediction head.
    pub fn layers(self) -> [(usize, usize); 3] {
        let Self {
            features: f,
            hidden: h,
            actions: a,
            gated,
            ..
        } = self;
        let heads = self.heads();
        [
            (
                h + f + a + heads.value.len() + heads.actor.len(),
                if gated { 2 * h } else { h },
            ),
            (h + a, h),
            (h, heads.legal.end),
        ]
    }

    pub fn parameters(self) -> usize {
        self.layers().into_iter().map(|(i, o)| (i + 1) * o).sum()
    }
}
