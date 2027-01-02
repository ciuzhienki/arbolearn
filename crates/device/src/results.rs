//! Decode the same kernel output straight into nested rows or contiguous columns.

use crate::{Error, Outcome, plan::Plan};
use arbolearn::root::{self, TrainingTargets};
use arbolearn::utility::{ActionEstimate, Utility};

pub(crate) fn coordinates<U: Utility>(values: &[f64]) -> Option<U> {
    // The utility only reads coordinates in the validated player range.
    #[allow(clippy::indexing_slicing)]
    (values.len() == usize::from(U::PLAYERS))
        .then(|| U::from_coordinates(|p| values[usize::from(p)]))
}

/// Use a dense decision as [`arbolearn::rl::planning::Nested`] targets without selecting a single player. Keep every slot, including unavailable actions with zero probability. The utility must represent the exact player coordinates, including any fixed sum.
impl<U: Utility> TryFrom<Outcome> for TrainingTargets<usize, U> {
    type Error = root::Error;

    fn try_from(out: Outcome) -> Result<Self, Self::Error> {
        let action = out.action.ok_or(root::Error::NoDecision)?;
        if action >= out.improved.len() {
            return Err(root::Error::Dimensions);
        }
        let value = root::read_payoff(&out.policy_value)?;
        let target = Self {
            policy: out.improved.into_iter().enumerate().collect(),
            value: Some(value),
        };
        target.policy_mass()?;
        Ok(target)
    }
}

/// Row-major arrays for numerical consumers. With `B` roots, `A` actions and `P`
/// players, all six arrays follow input order and keep masked slots in place.
/// No allocation is needed for individual roots, actions, or player vectors.
#[derive(Debug, Clone, PartialEq)]
pub struct Columns {
    pub actions: usize,
    pub players: usize,
    /// `[B]`, using -1 for a missing decision.
    pub action: Vec<i64>,
    /// `[B, A]`.
    pub visits: Vec<u32>,
    /// `[B, P]`.
    pub value: Vec<f64>,
    /// `[B, A]`.
    pub improved: Vec<f64>,
    /// `[B, P]`.
    pub policy_value: Vec<f64>,
    /// `[B, A, P]`.
    pub qvalues: Vec<f64>,
}

// The draw rescales even a row of already rounded training labels.
pub(crate) fn sample_probability(weights: &[f64], slot: usize) -> Option<f64> {
    root::Selection::Sample.probability(weights.iter().copied(), slot)
}

impl Outcome {
    /// Target statistics of an action for one player. Probability uses the
    /// same normalization as sampling `improved`. The baseline retains the
    /// original policy expectation. Masked slots have zero probability and Q.
    /// Non-decision roots and unknown indices return `None`.
    pub fn action_estimate(&self, action: usize, player: usize) -> Option<ActionEstimate> {
        self.action?;
        Some(ActionEstimate {
            value: *self.policy_value.get(player)?,
            q: *self.qvalues.get(action)?.get(player)?,
            probability: sample_probability(&self.improved, action)?,
        })
    }
}

impl Columns {
    /// As [`Outcome::action_estimate`] for one row, without materializing nested records.
    pub fn action_estimate(
        &self,
        row: usize,
        action: usize,
        player: usize,
    ) -> Option<ActionEstimate> {
        if *self.action.get(row)? < 0 || action >= self.actions || player >= self.players {
            return None;
        }
        let start = row.checked_mul(self.actions)?;
        let weights = self.improved.get(start..start.checked_add(self.actions)?)?;
        let slot = start + action;
        let coordinate = |i: usize| i.checked_mul(self.players)?.checked_add(player);
        Some(ActionEstimate {
            value: *self.policy_value.get(coordinate(row)?)?,
            q: *self.qvalues.get(coordinate(slot)?)?,
            probability: sample_probability(weights, action)?,
        })
    }
}

#[cfg(any(test, feature = "cuda"))]
mod packed;

pub(crate) enum Planes {
    Single(Vec<f32>),
    Double(Vec<f64>),
}

impl From<Vec<f32>> for Planes {
    fn from(data: Vec<f32>) -> Self {
        Self::Single(data)
    }
}

impl From<Vec<f64>> for Planes {
    fn from(data: Vec<f64>) -> Self {
        Self::Double(data)
    }
}

type Gather<T> = fn(T, &[usize]) -> T;

pub(crate) trait Output: Send + Sized {
    // Only final rows can be copied. A retained forest owns each tree.
    const GATHER: Option<Gather<Self>> = None;

    #[cfg(feature = "cuda")]
    fn read(plan: &Plan, results: &[u32], scores: &[f64]) -> Result<Self, Error> {
        plan.decode(results, scores)
    }

    fn allocate(batch: usize, actions: usize, players: usize) -> Self;
    fn write(&mut self, row: Row<'_, impl Copy + Into<f64>>);
    fn append_group(&mut self, group: Self);

    // Ordinary decisions and columns release their workspaces here. Only an explicitly requested forest takes ownership.
    fn retain(
        &mut self,
        _plan: &Plan,
        _result: &[u32],
        _tree: Vec<u32>,
        _data: Planes,
    ) -> Result<(), Error> {
        Ok(())
    }
}

pub(crate) struct Row<'a, F> {
    row: usize,
    batch: usize,
    actions: usize,
    players: usize,
    results: &'a [u32],
    scores: &'a [F],
}

// Kernel plane lengths and strides are fixed by the checked plan.
#[allow(clippy::indexing_slicing)]
impl<F: Copy + Into<f64>> Row<'_, F> {
    fn int(&self, plane: usize) -> u32 {
        self.results[self.row + plane * self.batch]
    }

    fn visits(&self) -> impl Iterator<Item = u32> {
        (0..self.actions).map(|a| self.int(3 + a))
    }

    fn scores(&self, start: usize, len: usize) -> impl Iterator<Item = f64> {
        (start..start + len).map(|plane| self.scores[self.row + plane * self.batch].into())
    }

    fn value_start(&self) -> usize {
        3 + 2 * self.actions
    }

    fn q_start(&self) -> usize {
        self.value_start() + 2 * self.players
    }
}

// The inverse index comes from the same validated set of compact rows.
#[allow(clippy::indexing_slicing)]
fn gather_vec<T: Clone>(rows: Vec<T>, index: &[usize]) -> Vec<T> {
    index.iter().map(|&i| rows[i].clone()).collect()
}

#[allow(clippy::indexing_slicing)]
fn gather_planes<T: Copy>(data: &[T], width: usize, index: &[usize]) -> Vec<T> {
    let mut full = Vec::with_capacity(index.len() * width);
    for &row in index {
        let start = row * width;
        full.extend_from_slice(&data[start..start + width]);
    }
    full
}

impl Output for Vec<i64> {
    const GATHER: Option<Gather<Self>> = Some(gather_vec);

    fn allocate(batch: usize, _: usize, _: usize) -> Self {
        Vec::with_capacity(batch)
    }

    fn write(&mut self, r: Row<'_, impl Copy + Into<f64>>) {
        self.push(i64::from(r.int(0)) - 1);
    }

    fn append_group(&mut self, group: Self) {
        self.extend(group);
    }
}

impl Output for Columns {
    const GATHER: Option<Gather<Self>> = Some(|c, index| Self {
        actions: c.actions,
        players: c.players,
        action: gather_vec(c.action, index),
        visits: gather_planes(&c.visits, c.actions, index),
        value: gather_planes(&c.value, c.players, index),
        improved: gather_planes(&c.improved, c.actions, index),
        policy_value: gather_planes(&c.policy_value, c.players, index),
        qvalues: gather_planes(&c.qvalues, c.actions * c.players, index),
    });

    #[cfg(feature = "cuda")]
    fn read(plan: &Plan, results: &[u32], scores: &[f64]) -> Result<Self, Error> {
        plan.read_columns(results, scores)
    }

    fn allocate(b: usize, a: usize, p: usize) -> Self {
        Self {
            actions: a,
            players: p,
            action: Vec::with_capacity(b),
            visits: Vec::with_capacity(b * a),
            value: Vec::with_capacity(b * p),
            improved: Vec::with_capacity(b * a),
            policy_value: Vec::with_capacity(b * p),
            qvalues: Vec::with_capacity(b * a * p),
        }
    }
    fn write(&mut self, r: Row<'_, impl Copy + Into<f64>>) {
        self.action.push(i64::from(r.int(0)) - 1);
        self.visits.extend(r.visits());
        self.value.extend(r.scores(r.value_start(), r.players));
        self.improved.extend(r.scores(3, r.actions));
        self.policy_value
            .extend(r.scores(r.value_start() + r.players, r.players));
        self.qvalues
            .extend(r.scores(r.q_start(), r.actions * r.players));
    }
    fn append_group(&mut self, group: Self) {
        self.action.extend(group.action);
        self.visits.extend(group.visits);
        self.value.extend(group.value);
        self.improved.extend(group.improved);
        self.policy_value.extend(group.policy_value);
        self.qvalues.extend(group.qvalues);
    }
}

impl Output for Vec<Outcome> {
    const GATHER: Option<Gather<Self>> = Some(gather_vec);

    fn allocate(b: usize, _: usize, _: usize) -> Self {
        Vec::with_capacity(b)
    }
    fn write(&mut self, r: Row<'_, impl Copy + Into<f64>>) {
        self.push(Outcome {
            action: r.int(0).checked_sub(1).map(|i| i as usize),
            visits: r.visits().collect(),
            value: r.scores(r.value_start(), r.players).collect(),
            improved: r.scores(3, r.actions).collect(),
            policy_value: r.scores(r.value_start() + r.players, r.players).collect(),
            qvalues: (0..r.actions)
                .map(|a| r.scores(r.q_start() + a * r.players, r.players).collect())
                .collect(),
        });
    }
    fn append_group(&mut self, group: Self) {
        self.extend(group);
    }
}

impl Plan {
    pub(crate) fn finish<T: Output>(
        &self,
        results: &[u32],
        scores: &[impl Copy + Into<f64>],
        tree: Vec<u32>,
        data: impl Into<Planes>,
    ) -> Result<T, Error> {
        let mut output: T = self.decode(results, scores)?;
        output.retain(self, results, tree, data.into())?;
        Ok(output)
    }

    pub fn decode<T: Output>(
        &self,
        results: &[u32],
        scores: &[impl Copy + Into<f64>],
    ) -> Result<T, Error> {
        let &[batch, actions, players, ..] = self.params.as_slice() else {
            return Err(Error::Dimensions);
        };
        if results.len() != self.result || scores.len() != self.scores {
            return Err(Error::Dimensions);
        }
        let (batch, actions, players) = (batch as usize, actions as usize, players as usize);
        let mut output = T::allocate(batch, actions, players);
        for row in 0..batch {
            let r = Row {
                row,
                batch,
                actions,
                players,
                results,
                scores,
            };
            if r.int(1) == 2 {
                return Err(Error::Transition { row });
            }
            // Skip scratch space used for noise and ranks, which can contain sentinels.
            let values = r.scores(r.value_start(), (2 + actions) * players);
            if r.int(1) != 0 || r.scores(3, actions).chain(values).any(|v| !v.is_finite()) {
                return Err(Error::Numerical { row });
            }
            output.write(r);
        }
        Ok(output)
    }
}
