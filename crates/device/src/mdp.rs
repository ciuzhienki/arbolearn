//! Compile an exact finite MDP to decision states and chance afterstates.
use crate::{Error, PackedTable, table::Snapshot};
use arbolearn::rl::{
    mdp::Mdp,
    planning::{FiniteModel, finite},
};

impl<P: Snapshot> PackedTable<P> {
    /// Use state indices and action slots unchanged. A stochastic action adds a chance node after the decision, with one slot per positive-probability outcome.
    /// Its incoming edge has zero reward and unit discount. Apply the learner's `gamma` only on real transitions. Each afterstate counts toward the depth limit.
    ///
    /// Supply one bootstrap estimate per state, or `None` for zero. Terminal estimates are always zero. A chance node starts with the one-step expectation of its branches.
    pub fn from_mdp(model: &Mdp, gamma: f64, estimates: Option<&[f64]>) -> Result<Self, Error> {
        Self::from_finite(&FiniteModel::new(model, gamma, estimates).map_err(convert)?)
    }

    /// Add learned values and decision priors to the known dynamics. Supply one row of nonnegative weights per state in action-slot order. Illegal slots, including every slot at a terminal, must be zero. A legal row with no mass uses uniform priors. Chance probabilities always come from the MDP.
    pub fn from_mdp_with_policy(
        model: &Mdp,
        gamma: f64,
        estimates: &[f64],
        priors: &[Vec<f64>],
    ) -> Result<Self, Error> {
        Self::from_finite(
            &FiniteModel::with_policy(model, gamma, estimates, priors).map_err(convert)?,
        )
    }
}

fn convert(error: finite::Error) -> Error {
    match error {
        finite::Error::Dimensions => Error::Dimensions,
        finite::Error::Discount => Error::Config,
        finite::Error::State(state) => Error::Model { state },
    }
}

#[cfg(test)]
mod tests;
