//! Validate and pack immutable model data once, independently of the search batch.

mod chance;
mod columns;
mod draft;
pub(crate) use draft::Draft;
pub(crate) mod cpu;
pub use columns::TableColumns;
mod graph;
pub use graph::{TableEvaluator, TableGame};
mod order;
mod single;
pub(crate) use order::shortlist;
mod pack;
pub(crate) use pack::normalize_replies;
mod values;
pub(crate) use values::Snapshot;

use std::sync::Arc;

use crate::Error;

/// Slots with zero prior are legal. A missing edge denotes an unavailable action.
#[derive(Clone, Debug)]
pub struct Edge {
    pub prior: f64,
    pub child: usize,
    pub reward: Vec<f64>,
    pub discount: f64,
}

#[derive(Clone, Debug)]
pub struct State {
    pub player: usize,
    pub chance: bool,
    pub value: Vec<f64>,
    /// Fixed width across all states. Use all `None` for a terminal.
    pub actions: Vec<Option<Edge>>,
}

/// A reusable transition table for a finite recurrent model. It may contain cycles.
///
/// Large deterministic batches can reuse a lazily ranked prefix of the positive priors for each requested decision state. A cached slot takes four bytes plus row metadata. Calling [`Self::with_values`] preserves the order. Cloning a table or changing its priors starts with an empty index. Masks and noise always use the supplied row's own scores.
pub type Table = PackedTable<f64>;

/// A compact single-precision snapshot. Pack directly with [`Self::new`],
/// [`Self::from_columns`], or [`Self::from_finite`] to avoid a full double-precision
/// model. Convert an existing double-precision table with [`Table::to_f32`].
pub type F32Table = PackedTable<f32>;

/// Packed model storage shared by [`Table`] and [`F32Table`]. Clones share
/// all model arrays. Updating a snapshot only copies the affected arrays.
#[derive(Clone, Debug)]
pub struct PackedTable<F> {
    pub(crate) states: usize,
    pub(crate) actions: usize,
    pub(crate) players: usize,
    pub(crate) stochastic: bool,
    // Only single-precision, deterministic multi-step backups need an error plane.
    pub(crate) compensated: bool,
    // Recurrent models attach the cost of a reusable state. Zero for
    // a table or a host callback whose state size is unknown.
    pub(crate) state_bytes: usize,
    order: order::Index,
    // Per state: player, chance flag, successor indices.
    pub(crate) index: Arc<Vec<u32>>,
    // Per state and action: discount followed by the reward vector. Both transition buffers survive policy and value updates.
    pub(crate) data: Arc<Vec<F>>,
    // Normalized priors in slot order, with -1 for an unavailable move. A value-only snapshot also shares this buffer.
    pub(crate) weights: Arc<Vec<F>>,
    // Per state and player, including chance and terminal states.
    pub(crate) values: Arc<Vec<F>>,
}

pub(crate) fn size(n: usize, columns: usize) -> Result<usize, Error> {
    n.checked_mul(columns)
        .filter(|&count| count <= i32::MAX as usize && count <= isize::MAX as usize / 8)
        .ok_or(Error::Dimensions)
}

impl Table {
    /// Replace decision priors with a Boltzmann distribution over one-step returns, using the current player's coordinate. Reads the stored child value, including explicit afterstate estimates. Chance probabilities, terminal values, and legal masks stay fixed.
    ///
    /// # Errors
    ///
    /// Reports the first state whose action return overflows.
    #[allow(clippy::indexing_slicing)]
    pub fn with_lookahead(mut self, rule: crate::Boltzmann) -> Result<Self, Error> {
        use arbolearn::utility::Backup;
        self.order = order::Index::default();
        // Table construction validates child indices, players, and the complete stride.
        let step = self.players + 1;
        let stride = self.actions * step;
        let data = &self.data;
        let weights = Arc::make_mut(&mut self.weights);
        let mut actions = Vec::with_capacity(self.actions);
        let mut scores = Vec::with_capacity(self.actions);
        for (state, index) in self.index.chunks_exact(2 + self.actions).enumerate() {
            if index[1] != 0 {
                continue;
            }
            let player = index[0] as usize;
            scores.clear();
            actions.clear();
            for (i, &child) in index[2..].iter().enumerate() {
                let edge = state * stride + i * step;
                let slot = state * self.actions + i;
                if weights[slot] < 0. {
                    continue;
                }
                let path = Backup {
                    reward: data[edge + player + 1],
                    discount: data[edge],
                };
                actions.push(slot);
                scores.push(path.apply(self.values[child as usize * self.players + player]));
            }
            if scores.is_empty() {
                continue;
            }
            rule.normalize(&mut scores)
                .map_err(|_| Error::Model { state })?;
            for (&i, &p) in actions.iter().zip(&scores) {
                weights[i] = p;
            }
        }
        Ok(self)
    }

    /// Apply potential-based shaping to each legal transition and each value.
    ///
    /// Supply one finite potential per state and player, including chance nodes. Terminal rows must be zero so the final payoffs stay fixed. Call this after installing any frozen network. Priors and discounts are unchanged. For a fixed path, add the starting potential back to recover the original return up to rounding.
    ///
    /// # Errors
    ///
    /// Rejects incompatible dimensions, nonzero terminal potentials, and non-finite inputs or outputs.
    pub fn with_potential<F: AsRef<[f64]>>(mut self, potential: &[F]) -> Result<Self, Error> {
        use arbolearn::utility::Backup;

        if potential.len() != self.states {
            return Err(Error::Dimensions);
        }
        let slot = self.players + 1;
        let rows = self
            .index
            .chunks_exact(self.actions + 2)
            .zip(Arc::make_mut(&mut self.values).chunks_exact_mut(self.players))
            .zip(self.weights.chunks_exact(self.actions))
            .zip(Arc::make_mut(&mut self.data).chunks_exact_mut(self.actions * slot));
        for (state, ((((indices, values), weights), edges), phi)) in rows.zip(potential).enumerate()
        {
            let invalid = Error::Model { state };
            let phi = phi.as_ref();
            if phi.len() != values.len() || !phi.iter().all(|x| x.is_finite()) {
                return Err(invalid);
            }
            let mut terminal = true;
            for ((edge, &child), &prior) in edges
                .chunks_exact_mut(slot)
                .zip(indices.iter().skip(2))
                .zip(weights)
            {
                let [discount, reward @ ..] = edge else {
                    return Err(Error::Dimensions);
                };
                if prior < 0. {
                    continue;
                }
                terminal = false;
                let next = potential
                    .get(child as usize)
                    .ok_or(invalid.clone())?
                    .as_ref();
                for ((r, &p), &q) in reward.iter_mut().zip(phi).zip(next) {
                    *r = Backup {
                        reward: *r,
                        discount: *discount,
                    }
                    .shaped(p, q)
                    .reward;
                }
            }
            if terminal && phi.iter().any(|&x| x != 0.) {
                return Err(invalid);
            }
            for (value, p) in values.iter_mut().zip(phi) {
                *value -= p;
            }
            if !values.iter().chain(edges.iter()).all(|x| x.is_finite()) {
                return Err(invalid);
            }
        }
        Ok(self)
    }

    /// Evaluate a frozen policy and value network once per decision state.
    ///
    /// Provide one feature vector per state and the row-major parameters of
    /// [`crate::nn::mlp()`]. Its outputs are one logit per slot followed by one value per player. Illegal slots never influence the softmax. Terminal payoffs, chance probabilities and explicit afterstate values are preserved.
    /// If afterstate estimates should follow changed decision values in an MDP, use [`Self::from_mdp_with_policy`] to recompute them instead.
    ///
    /// Search can now reuse these predictions on both CPU and CUDA. Rebuild the table when the parameters or state representation change.
    ///
    /// # Errors
    ///
    /// Rejects incompatible dimensions and non-finite inputs, weights, or predictions.
    pub fn with_mlp<F: AsRef<[f64]>>(
        mut self,
        features: &[F],
        weights: &[f64],
    ) -> Result<Self, Error> {
        let inputs = features.first().ok_or(Error::Dimensions)?.as_ref().len();
        if self.states != features.len() {
            return Err(Error::Dimensions);
        }
        crate::nn::Mlp::validate(inputs, self.actions, self.players, weights)?;
        self.order = order::Index::default();
        let mut logits = vec![0.; self.actions];
        let rows = self
            .index
            .chunks_exact(self.actions + 2)
            .zip(Arc::make_mut(&mut self.values).chunks_exact_mut(self.players))
            .zip(Arc::make_mut(&mut self.weights).chunks_exact_mut(self.actions));
        for (state, (((indices, values), weights_row), features)) in rows.zip(features).enumerate()
        {
            let x = features.as_ref();
            if x.len() != inputs || !x.iter().all(|v| v.is_finite()) {
                return Err(Error::Model { state });
            }
            if indices.get(1) != Some(&0) {
                continue;
            }
            if !weights_row.iter().any(|p| *p >= 0.) {
                continue;
            }
            if !crate::nn::mlp(weights, x, &mut logits, values) {
                return Err(Error::Model { state });
            }
            pack::install_logits(weights_row, &mut logits).ok_or(Error::Model { state })?;
        }
        Ok(self)
    }
}

impl<F> PackedTable<F> {
    pub fn states(&self) -> usize {
        self.states
    }
    pub fn actions(&self) -> usize {
        self.actions
    }
    pub fn players(&self) -> usize {
        self.players
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, Root};

    fn edge(child: usize, prior: f64) -> Option<Edge> {
        Some(Edge {
            prior,
            child,
            reward: vec![0.],
            discount: 1.0,
        })
    }

    fn rows() -> Vec<State> {
        vec![
            State {
                player: 0,
                chance: false,
                value: vec![9.],
                actions: vec![edge(1, 1.), None, edge(2, 1.)],
            },
            State {
                player: 0,
                chance: true,
                value: vec![3.],
                actions: vec![edge(0, 3.), edge(2, 1.), None],
            },
            State {
                player: 0,
                chance: false,
                value: vec![4.],
                actions: vec![None, None, None],
            },
        ]
    }

    #[test]
    fn malformed_model_rows_cannot_shift_the_next_states_slots() {
        let mut short = rows();
        short[1].actions.pop();
        let mut wide = rows();
        wide[1].value.push(0.);
        let mut missing = rows();
        missing[0].actions[0].as_mut().unwrap().reward.clear();
        for (states, state) in [(short, 1), (wide, 1), (missing, 0)] {
            assert_eq!(Table::new(&states).unwrap_err(), Error::Model { state });
        }
    }

    #[test]
    fn potential_shifts_chance_and_decision_values_once_on_cycles() {
        let mut graph = rows();
        graph[0].actions[0].as_mut().unwrap().discount = 0.5;
        graph[1].actions[0].as_mut().unwrap().discount = 0.;
        let shifted = Table::new(&graph)
            .unwrap()
            .with_potential(&[[2.], [-4.], [0.]])
            .unwrap();
        graph[0].value[0] = 7.;
        graph[1].value[0] = 7.;
        graph[0].actions[0].as_mut().unwrap().reward[0] = -4.;
        graph[0].actions[2].as_mut().unwrap().reward[0] = -2.;
        for edge in graph[1].actions.iter_mut().flatten() {
            edge.reward[0] = 4.;
        }
        let expected = Table::new(&graph).unwrap();
        assert_eq!(shifted.index, expected.index);
        assert_eq!(shifted.data, expected.data);
        assert_eq!(shifted.weights, expected.weights);
        assert_eq!(shifted.values, expected.values);
    }

    #[test]
    fn potential_rejects_invalid_rows_and_overflow() {
        let table = Table::new(&rows()).unwrap();
        for phi in [
            vec![vec![0.]; 2],
            vec![vec![0.], vec![], vec![0.]],
            vec![vec![0.], vec![f64::NAN], vec![0.]],
            vec![vec![0.], vec![1.], vec![1.]],
            vec![vec![f64::MAX], vec![-f64::MAX], vec![0.]],
        ] {
            assert!(table.clone().with_potential(&phi).is_err());
        }
    }

    #[test]
    fn guide_only_legal_decisions_and_use_the_acting_player() {
        let rule = crate::Boltzmann::new(0.25).unwrap();
        let plain = Table::new(&rows()).unwrap();
        let guided = plain.clone().with_lookahead(rule).unwrap();
        let config = Config {
            budget: 0,
            ..Default::default()
        };
        let roots = [Root::new(0), Root::new(1), Root::new(2)];
        let a = plain.search(&roots, config).unwrap();
        let b = guided.search(&roots, config).unwrap();
        assert_eq!(a[1..], b[1..]);
        assert_eq!(b[0].action, Some(2));
        assert_eq!(b[0].improved[1], 0.);
        assert!((b[0].improved[2] - 1. / (1. + (-4.0_f64).exp())).abs() < 1e-12);
        let mut multi = rows();
        for row in &mut multi {
            row.player = 1;
            row.value.push(-row.value[0]);
            for e in row.actions.iter_mut().flatten() {
                e.reward.push(0.);
            }
        }
        let table = Table::new(&multi).unwrap().with_lookahead(rule).unwrap();
        assert_eq!(table.search(&roots, config).unwrap()[0].action, Some(0));
    }

    #[test]
    fn masked_logits_and_values_are_compiled_once_without_changing_chance_or_terminal() {
        let table = Table::new(&rows()).unwrap();
        // One hidden unit. The largest logit is illegal and must never set the origin.
        let weights = [1., 0., 1., 0., 2., 3., -1., 1e6, -2., 1.];
        let network = table.with_mlp(&[[2.], [0.], [0.]], &weights).unwrap();
        let mut expected = rows();
        expected[0].value[0] = 7.;
        expected[0].actions[0] = edge(1, (-1f64).exp());
        let compiled = Table::new(&expected).unwrap();
        let roots = [Root::new(0), Root::new(1), Root::new(2)];
        for budget in [0, 1, 2, 13, 128] {
            let options = Config {
                budget,
                ..Default::default()
            };
            assert_eq!(
                network.search(&roots, options),
                compiled.search(&roots, options)
            );
        }
    }

    #[test]
    fn incompatible_frozen_inputs_and_nonfinite_outputs_are_errors() {
        let table = Table::new(&rows()).unwrap();
        let weights = [1., 0., 1., 0., 2., 3., -1., 1e6, -2., 1.];
        for n in [0, 3, 4, 5, 9] {
            assert!(table.clone().with_mlp(&[[0.]; 3], &weights[..n]).is_err());
        }
        assert!(table.clone().with_mlp(&[[0.]; 2], &weights).is_err());
        assert!(
            table
                .clone()
                .with_mlp(&[vec![0.], vec![], vec![0.]], &weights)
                .is_err()
        );
        assert!(table.clone().with_mlp(&[[f64::NAN]; 3], &weights).is_err());
        assert!(table.clone().with_mlp(&[[f64::MAX]; 3], &weights).is_err());
        assert!(table.with_mlp(&[[1.]; 3], &[f64::NAN; 10]).is_err());
    }
}
