//! The traits that a game implements.

use std::fmt::Debug;

mod _history;
pub use _history::HistoryTree;

pub use crate::utility::{GeneralSum, Player, Utility, ZeroSum};

/// The answer of a path check: what an action of the legal superset does on the path that reached a state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step<U> {
    /// The action was played.
    Legal,
    /// The action is illegal on this path, as a repetition under superko is; the state is unchanged.
    Illegal,
    /// The action ends the game on this path with these utilities, as a draw by repetition does; the state is unchanged.
    Terminal(U),
}

/// A rules engine: a state that lists its legal actions, plays one, and reports the end.
pub trait Game: Clone {
    /// An action, distinguished within one state.
    type Action: Copy + Eq + Debug;
    /// The utility type, usually [`ZeroSum`].
    type Utility: Utility;
    /// Whether actions pay rewards and discount what follows them (`docs/design/estimation.md`); false, the default, keeps no reward or discount on edges, and the compiler removes their handling.
    const REWARDS: bool = false;

    /// Enclose real-valued returns in the proof bounds. Edge estimates always use [`crate::utility::Backup::apply`] with one rounding. The default `false` uses that same arithmetic for bounds.
    ///
    /// With `true`, proof bounds round outwards after each affine backup. Probabilities are the stored weights at a chance node, normalized by their exact sum. A decision can be solved without a point value if its lower bound beats all alternatives. Rounding can leave overlapping intervals even after all visits. Terminal values and user-supplied solver proofs must be exact.
    const ENCLOSE_RETURNS: bool = false;

    /// Set this to `true` only if every legal path visits each nonempty [key](Self::key) at most once. Different paths may still reach the same key. This guarantee lets early stopping bound the number of votes each remaining simulation can add at the root. A false guarantee can change the selected move. The default allows cycles. Games without keys need no declaration.
    const ACYCLIC_KEYS: bool = false;

    /// The player to move; unused once the game is over.
    fn to_move(&self) -> Player;

    /// Appends the legal actions to `out`, or at a chance state the outcomes of [`Game::chance_outcomes`]; a state with an outcome has none, and a state without one has at least one.
    ///
    /// With rules that depend on the history, such as superko, these are the actions legal by the Markov core of the state, a superset of those legal on the path that reached it; [`Game::try_play`] checks the path.
    fn legal_actions(&self, out: &mut Vec<Self::Action>);

    /// Plays a legal action.
    fn play(&mut self, action: Self::Action);

    /// Plays an action of the legal superset if it is legal on the path that reached this state, which the state remembers, and says what it did. The state changes only when the answer is [`Step::Legal`].
    ///
    /// The default plays every action, for games whose rules do not depend on the history; the search then pays one predictable branch per step.
    fn try_play(&mut self, action: Self::Action) -> Step<Self::Utility> {
        self.play(action);
        Step::Legal
    }

    /// The result of [`Game::try_play`] for one listed action without changing the state.
    ///
    /// The search uses this when it needs only a path check, such as when filtering a root. The default tries the move on a copy. Override it to avoid that copy, for example by testing a predicted board hash against the history. Games without path rules may always return [`Step::Legal`].
    ///
    /// Keep [`Game::try_play`] consistent with this answer, including path terminals. Its default still plays every listed action.
    fn check_play(&self, action: Self::Action) -> Step<Self::Utility> {
        self.clone().try_play(action)
    }

    /// The utilities once the game is over, and `None` before.
    fn outcome(&self) -> Option<Self::Utility>;

    /// The reward that playing `action` in this state pays every player, and the discount in `[0, 1]` of the values after it, read only when [`Game::REWARDS`] holds. The value of the edge is `reward + discount * V(child)`. With rewards, [`Game::utility_range`] must hold the value of every edge as well as every outcome, and a constant sum narrows bounds only when [`Utility::fixed_sum`] fixes it at zero. The default pays nothing and discounts nothing.
    fn reward(&self, action: Self::Action) -> (Self::Utility, f64) {
        let _ = action;
        (Self::Utility::zero(), 1.0)
    }

    /// Whether nature moves in this state, a chance node or afterstate: if so, appends each outcome with its probability to `out`, which arrives cleared, and returns true.
    ///
    /// Outcomes are actions that [`Game::play`] and [`Game::try_play`] apply, and `legal_actions` lists the same ones, so that evaluators need no special case; [`Game::to_move`] is unused at such a state. Probabilities must be finite and not negative with a positive sum; the search normalizes them. The search weights the values of the outcomes by their probabilities and allocates visits to track them (`docs/design/estimation.md`, chance nodes). The default, no chance, costs one predictable branch per expansion and per backup step.
    fn chance_outcomes(&self, out: &mut Vec<(Self::Action, f64)>) -> bool {
        let _ = out;
        false
    }

    /// A Markov key: equal keys must mean equal legal actions, transitions, rewards, and player to move. Two states with the same key share one node of the graph, so the key must be exact or a hash of at least 128 bits. The default, no key, makes the graph a tree, and the compiler removes the lookups.
    ///
    /// Keys may admit cycles if [`Game::try_play`] eventually breaks each cycle with [`Step::Illegal`] or [`Step::Terminal`]. For example, a game can allow a second occurrence and declare a draw on the third. Leave [`Self::ACYCLIC_KEYS`] at its default in that case. A cycle without a path rule can prevent a packet from terminating.
    fn key(&self) -> Option<u128> {
        None
    }

    /// Two corners of a box that holds the utilities of every outcome of the game: for each player, one of them holds its worst utility and the other its best. With [`ZeroSum`], the worst and the best utilities of player 0. Declaring them lets the search prove values, prune, and stop (`docs/design/bounds.md`). The search reads them from its root state.
    ///
    /// The default declares nothing, and the search keeps averages only. If
    /// [`Game::try_play`] may return a path answer, leave this unset and use
    /// [`HistoryTree`] for proofs. A proof on a shared node could otherwise reach a history where its winning move is illegal before any check fails.
    fn utility_range(&self) -> Option<(Self::Utility, Self::Utility)> {
        None
    }

    /// The common total of all players' terminal utilities, unless [`Utility::fixed_sum`] fixes it. The search reads it from the root of a game without edge rewards and checks supplied proofs against it. With [`Game::utility_range`] and [`Game::ENCLOSE_RETURNS`], it can also narrow decision bounds. This requires the stored terminal coordinates to sum to the declared total in exact real arithmetic. Independently rounded expectations can lose the total. See `docs/design/details/bounds-algebra.md`. The default declares nothing.
    fn constant_sum(&self) -> Option<f64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_sum_negates_for_the_second_player() {
        let u = ZeroSum(0.25);
        assert_eq!(u.of(0), 0.25);
        assert_eq!(u.of(1), -0.25);
        assert_eq!(u.plus_scaled(ZeroSum(1.0), 0.5), ZeroSum(0.75));
        assert_eq!(u.scaled(2.0), ZeroSum(0.5));
        assert_eq!(ZeroSum::zero(), ZeroSum(0.0));
        assert_eq!(
            ZeroSum::from_coordinates(|p| f64::from(p) + 0.5),
            ZeroSum(0.5)
        );
        assert_eq!((ZeroSum::PLAYERS, ZeroSum::fixed_sum()), (2, Some(0.0)));
    }

    #[test]
    fn general_sum_keeps_one_coordinate_per_player() {
        let u = GeneralSum([1.0, 0.0, 2.0]);
        assert_eq!((u.of(0), u.of(1), u.of(2)), (1.0, 0.0, 2.0));
        assert_eq!(
            u.plus_scaled(GeneralSum([2.0, 2.0, 2.0]), 0.5),
            GeneralSum([2.0, 1.0, 3.0])
        );
        assert_eq!(u.scaled(2.0), GeneralSum([2.0, 0.0, 4.0]));
        assert_eq!(
            GeneralSum::<3>::from_coordinates(f64::from),
            GeneralSum([0.0, 1.0, 2.0])
        );
        assert_eq!(
            (GeneralSum::<3>::PLAYERS, GeneralSum::<3>::fixed_sum()),
            (3, None)
        );
    }
}
