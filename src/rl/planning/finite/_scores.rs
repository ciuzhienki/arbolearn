//! Score a frozen decision layer without materializing child predictions.

use super::{Discrete, Error, FiniteModel};
use crate::rl::control::{Scorer, Scores};

type View = Discrete<usize, usize>;

impl FiniteModel {
    fn score_row(&self, obs: &View) -> Result<Scores<usize>, Error> {
        let invalid = Error::State(obs.state);
        let node = self
            .nodes
            .get(obs.state)
            .filter(|node| !node.chance && !node.edges.is_empty())
            .ok_or(invalid)?;
        // Compiled decision edges are unique and ordered. A complete menu
        // needs neither a duplicate check nor a binary search per action.
        let complete = obs
            .actions
            .iter()
            .copied()
            .eq(node.edges.iter().map(|e| e.action));
        if !complete {
            obs.check_actions().map_err(|_| invalid)?;
        }
        let mut values = Vec::with_capacity(obs.actions.len());
        for (slot, &action) in obs.actions.iter().enumerate() {
            let edge = if complete {
                node.edges.get(slot)
            } else {
                self.edge(obs.state, action)
            }
            .ok_or(invalid)?;
            values.push((action, self.score(obs.state, edge)?));
        }
        Ok(Scores { player: 0, values })
    }
}

impl Scorer<View> for &FiniteModel {
    type Action = usize;
    type Utility = f64;
    type Error = Error;

    fn scores(&mut self, observations: &[&View]) -> Result<Vec<Scores<usize>>, Error> {
        observations.iter().map(|obs| self.score_row(obs)).collect()
    }
}

impl Scorer<View> for FiniteModel {
    type Action = usize;
    type Utility = f64;
    type Error = Error;

    fn scores(&mut self, observations: &[&View]) -> Result<Vec<Scores<usize>>, Error> {
        (&*self).scores(observations)
    }
}
