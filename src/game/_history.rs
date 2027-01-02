//! Exact search with path-dependent legality and terminal utilities.
use super::{Game, Player, Step};

/// Turn a history-sensitive game into an ordinary tree suitable for proofs.
/// Every node keeps its own path. Legal actions are filtered before evaluation and a repetition result becomes a real terminal. No transposition keys are shared. This trades memory and extra path checks for sound proof reuse within the same subtree. Use the wrapper's legal moves in your evaluator.
///
/// The underlying state must include the entire relevant history. A live decision must have a legal continuation. A live chance node must have positive legal probability mass, which the search renormalizes.
#[derive(Clone, Debug)]
pub struct HistoryTree<G: Game> {
    state: G,
    range: (G::Utility, G::Utility),
    terminal: Option<G::Utility>,
}

impl<G: Game> HistoryTree<G> {
    /// Supply bounds on every possible return, including path outcomes and rewards. The inner game can leave [`Game::utility_range`] unset.
    pub fn new(state: G, range: (G::Utility, G::Utility)) -> Self {
        Self {
            state,
            range,
            terminal: None,
        }
    }

    /// State for evaluation. At a path terminal this is the state just before the final move. Read the result through [`Game::outcome`].
    pub fn state(&self) -> &G {
        &self.state
    }

    fn allowed(&self, action: G::Action) -> bool {
        !matches!(self.state.check_play(action), Step::Illegal)
    }
}

impl<G: Game> Game for HistoryTree<G> {
    type Action = G::Action;
    type Utility = G::Utility;
    const REWARDS: bool = G::REWARDS;
    const ENCLOSE_RETURNS: bool = G::ENCLOSE_RETURNS;

    fn to_move(&self) -> Player {
        self.state.to_move()
    }

    fn legal_actions(&self, out: &mut Vec<G::Action>) {
        if self.outcome().is_none() {
            let prefix = out.len();
            self.state.legal_actions(out);
            let mut index = 0;
            out.retain(|&a| {
                index += 1;
                index <= prefix || self.allowed(a)
            });
        }
    }

    fn chance_outcomes(&self, out: &mut Vec<(G::Action, f64)>) -> bool {
        if self.outcome().is_some() || !self.state.chance_outcomes(out) {
            return false;
        }
        out.retain(|&(a, _)| self.allowed(a));
        true
    }

    fn check_play(&self, _: G::Action) -> Step<G::Utility> {
        // The lists already exclude forbidden moves and turn path terminals into ordinary children.
        Step::Legal
    }

    fn play(&mut self, action: G::Action) {
        let result = self.try_play(action);
        debug_assert_eq!(result, Step::Legal);
    }

    fn try_play(&mut self, action: G::Action) -> Step<G::Utility> {
        match self.state.try_play(action) {
            Step::Legal => {}
            Step::Terminal(u) => self.terminal = Some(u),
            Step::Illegal => return Step::Illegal,
        }
        Step::Legal
    }

    fn outcome(&self) -> Option<G::Utility> {
        self.terminal.or_else(|| self.state.outcome())
    }
    fn utility_range(&self) -> Option<(G::Utility, G::Utility)> {
        Some(self.range)
    }
    fn constant_sum(&self) -> Option<f64> {
        self.state.constant_sum()
    }
    fn reward(&self, action: G::Action) -> (G::Utility, f64) {
        self.state.reward(action)
    }
}
