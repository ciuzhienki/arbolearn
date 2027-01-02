//! The policies, priors, and random streams used by the measured search and the live viewer.

use super::{Move, Othello};
use arbolearn::game::ZeroSum;
use arbolearn::rng::Rng;
use arbolearn::search::{Config, Interior, Noise, RootPolicy, Search, Spec};

/// All engines use uniform priors and the same choice of leaf value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Eval {
    /// One uniformly random playout to the end.
    Rollout,
    /// Zero, to isolate the cost of search bookkeeping.
    Constant,
}

pub struct Leaves {
    eval: Eval,
    rng: Rng,
}

impl Leaves {
    pub fn new(seed: u64, eval: Eval) -> Self {
        Self {
            eval,
            rng: Rng::new(seed ^ 0x5eed),
        }
    }

    pub fn value(&mut self, state: &Othello) -> ZeroSum {
        match self.eval {
            Eval::Rollout => ZeroSum(f64::from(state.rollout(&mut self.rng))),
            Eval::Constant => ZeroSum(0.0),
        }
    }
}

pub fn new_search(root: &Othello, seed: u64, interior: Interior) -> Search<Othello> {
    Search::new(
        *root,
        Config {
            seed,
            interior,
            ..Config::default()
        },
    )
}

pub fn policy(budget: u32, interior: Interior) -> Spec<Move> {
    // Evaluation play turns off Gumbel noise. Index baselines use their interior rule at the root too.
    let mut spec = Spec {
        noise: Noise::Zero,
        ..Spec::halving(budget)
    };
    if interior != Interior::Tracking {
        spec.root = RootPolicy::Interior;
    }
    spec
}
