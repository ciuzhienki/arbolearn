//! Helpers shared by the core checks and the integration benchmark.

use crate::driver::{Evaluated, Evaluator};
use crate::game::{Game, ZeroSum};

/// Values zero and uniform priors.
pub struct Uniform;

impl<G: Game<Utility = ZeroSum>> Evaluator<G> for Uniform {
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<G::Action, ZeroSum>>) {
        let mut actions = Vec::new();
        for state in batch {
            actions.clear();
            state.legal_actions(&mut actions);
            let n = actions.len().max(1) as f32;
            out.push(Evaluated {
                value: ZeroSum(0.0),
                actions: actions.clone(),
                priors: vec![1.0 / n; actions.len()],
            });
        }
    }
}

/// The legal actions of a state, as `legal_actions` lists them.
pub fn legal<G: Game>(state: &G) -> Vec<G::Action> {
    let mut actions = Vec::new();
    state.legal_actions(&mut actions);
    actions
}
