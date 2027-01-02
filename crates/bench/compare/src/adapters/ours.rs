//! One visit per step with Othello bounds. Tracking uses sequential halving without noise at the root. An index baseline uses the same rule at every decision.

use super::Eval;
use crate::othello::policy::{Leaves, new_search, policy};
use crate::othello::{Move, Othello};
use arbolearn::driver::{lockstep, single};
use arbolearn::search::{Interior, Search, Spec};

// The historical driver asks only for a value and priors. It enumerates legal moves itself.
#[cfg(arbolearn_legacy)]
impl arbolearn::driver::Evaluator<Othello> for Leaves {
    fn evaluate(
        &mut self,
        batch: &[&Othello],
        out: &mut Vec<arbolearn::driver::Evaluated<arbolearn::game::ZeroSum>>,
    ) {
        for &state in batch {
            let value = self.value(state);
            let n = if state.is_over() {
                0
            } else {
                state.move_mask().count_ones().max(1) as usize
            };
            out.push(arbolearn::driver::Evaluated {
                value,
                priors: vec![1.0 / n.max(1) as f32; n],
            });
        }
    }
}

fn start(root: &Othello, budget: u32, seed: u64, interior: Interior) -> Search<Othello> {
    let mut search = new_search(root, seed, interior);
    search
        .begin(policy(budget, interior))
        .expect("a fresh search accepts a budget");
    search
}

pub fn best_move(root: &Othello, budget: u32, seed: u64, eval: Eval, interior: Interior) -> Move {
    let mut search = start(root, budget, seed, interior);
    finish(&mut search, seed, eval)
}

fn finish(search: &mut Search<Othello>, seed: u64, eval: Eval) -> Move {
    single(search, &mut Leaves::new(seed, eval), 1, || false)
        .expect("the evaluator follows the protocol");
    search
        .outcome()
        .played_action()
        .expect("a position with moves has a played action")
}

/// A single graph for both players. Every decision counts inherited visits toward the cap.
pub struct Session {
    search: Search<Othello>,
    spec: Spec<Move>,
}

impl Session {
    pub fn new(root: &Othello, budget: u32, seed: u64, interior: Interior) -> Self {
        Self {
            search: new_search(root, seed, interior),
            spec: Spec {
                #[cfg(not(arbolearn_legacy))]
                statistics: arbolearn::search::Statistics::Extend,
                ..policy(budget, interior)
            },
        }
    }

    pub fn best_move(&mut self, seed: u64) -> Move {
        self.search.begin(self.spec.clone()).expect("drained graph");
        finish(&mut self.search, seed, Eval::Rollout)
    }

    pub fn advance(&mut self, action: Move) {
        self.search.advance(action).expect("legal self-play move");
    }
}

pub fn batch(
    roots: &[Othello],
    budget: u32,
    seed: u64,
    eval: Eval,
    interior: Interior,
) -> Vec<Move> {
    let mut searches: Vec<Search<Othello>> = roots
        .iter()
        .enumerate()
        .map(|(i, r)| start(r, budget, seed.wrapping_add(i as u64), interior))
        .collect();
    lockstep(&mut searches, &mut Leaves::new(seed, eval), 1, || false)
        .expect("the evaluator follows the protocol");
    searches
        .iter()
        .map(|s| {
            s.outcome()
                .played_action()
                .expect("a position with moves has a played action")
        })
        .collect()
}
