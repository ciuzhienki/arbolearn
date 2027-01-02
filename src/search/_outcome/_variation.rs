//! Playable lines through a graph whose nodes may also contain visits from other histories.

use super::{Environment, Outcome};
use crate::game::Step;
use crate::search::_store::NONE;
use std::cmp::Reverse;

impl<G: Environment> Outcome<'_, G> {
    /// The played action followed by the most visited legal continuation at each node. Ties favor the larger prior. A solver's certified move takes precedence even without visits. The line stops at a terminal on this history, when there is no known continuation, or after as many moves as the graph has nodes.
    #[must_use]
    pub fn principal_variation(&self) -> Vec<G::Action> {
        self.search
            .played_edge()
            .map_or_else(Vec::new, |edge| self.line(edge, usize::MAX))
    }

    /// A continuation starting with a given root action or chance outcome. The limit includes the first move. Later moves follow the same rule as [`Self::principal_variation`].
    ///
    /// Returns `None` for an unknown, excluded, or illegal first move. For an allowed move, zero plies gives an empty vector. An unexpanded move gives just the move when the limit permits it.
    #[must_use]
    pub fn variation(&self, action: G::Action, max_plies: usize) -> Option<Vec<G::Action>> {
        let edge = self.search.root_edge(action)?;
        (!self.search.excluded(edge)).then(|| self.line(edge, max_plies))
    }

    /// Yields each allowed root action and its [variation](Self::variation) in stored order. Only the lines read from the iterator are replayed. The root is scanned once even when every action is requested.
    pub fn variations(
        &self,
        max_plies: usize,
    ) -> impl Iterator<Item = (G::Action, Vec<G::Action>)> + '_ {
        let s = self.search;
        let len = s.store.node(s.root).map_or(0, |node| node.len);
        (0..len).filter_map(move |edge| {
            if s.excluded(edge) {
                return None;
            }
            Some((s.store.action(s.root, edge)?, self.line(edge, max_plies)))
        })
    }

    fn line(&self, first: u32, limit: usize) -> Vec<G::Action> {
        let s = self.search;
        let limit = limit.min(s.store.nodes.len());
        let mut line = Vec::new();
        if limit == 0 {
            return line;
        }
        let Some(action) = s.store.action(s.root, first) else {
            return line;
        };
        line.push(action);
        // The root mask already checked legality. Replay only if a child could extend the line.
        if limit == 1 {
            return line;
        }
        let mut node = s.child_of(s.root, first);
        if node == NONE {
            return line;
        }
        let mut state = s.root_state.clone();
        if state.apply(action) != Step::Legal {
            return line;
        }
        while node != NONE && line.len() < limit {
            if let Some(edge) = s.store.certified_move(node)
                && let Some(action) = s.store.action(node, edge)
                && state.apply(action) != Step::Illegal
            {
                line.push(action);
                break;
            }
            let Some((action, child)) = self.continuation(node, &mut state) else {
                break;
            };
            line.push(action);
            node = child;
        }
        line
    }

    fn continuation(&self, node: u32, state: &mut G) -> Option<(G::Action, u32)> {
        let s = self.search;
        let candidates = || {
            s.store.touched(node).filter_map(|i| {
                let visits = *s.store.stats.visits.get(i)?;
                let edge = *s.store.stats.edge.get(i)?;
                (visits > 0).then_some((Reverse(visits), edge))
            })
        };
        let mut play = |edge| {
            let action = s.store.action(node, edge)?;
            match state.apply(action) {
                Step::Illegal => None,
                Step::Legal => Some((action, s.child_of(node, edge))),
                Step::Terminal(_) => Some((action, NONE)),
            }
        };
        // Usually one scan and one transition suffice. Only rank the alternatives if history rejected the leader.
        let (_, first) = candidates().min()?;
        if let Some(next) = play(first) {
            return Some(next);
        }
        let mut rest: Vec<_> = candidates().filter(|&(_, edge)| edge != first).collect();
        rest.sort_unstable();
        rest.into_iter().find_map(|(_, edge)| play(edge))
    }
}
