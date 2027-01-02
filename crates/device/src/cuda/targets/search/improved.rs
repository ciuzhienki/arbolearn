//! Retain the original recommendation distribution in row order, including completed actions.

#![allow(clippy::indexing_slicing, clippy::too_many_arguments)]

use super::{Buffer, CudaDecisionBatch, CudaForest, CudaRollout, CudaSearch, Error, Source, check};
use crate::cuda::targets::kernel::ordered;
use cubecl::prelude::*;

use crate::cuda::targets::training::{
    CudaTrainingLabels, CudaTrainingMask, CudaTrainingSource, sealed,
};

#[cube]
pub(crate) fn decision<F: Float>(
    row: usize,
    rows: usize,
    actions: usize,
    players: usize,
    result: &[u32],
    scores: &[F],
) -> u32 {
    let mut state = check(row, rows, actions, players, F::max_value(), result, scores);
    // A forced move or zero-budget policy can be a decision with no visits.
    if state == 0 && result[row] > 0 {
        state = 1;
    }
    state
}

// CubeCL uses scalar comparisons inside kernels.
#[allow(clippy::manual_range_contains)]
#[cube(launch)]
fn original<F: Float>(
    actions: usize,
    players: usize,
    result: &[u32],
    scores: &[F],
    policy: &mut [f64],
    value: &mut [f64],
    status: &mut [u32],
    #[comptime] single: bool,
) {
    let row = ABSOLUTE_POS;
    let rows = status.len();
    if row < rows {
        let mut state = decision(row, rows, actions, players, result, scores);
        let mut mass = 0.0_f64;
        let mut valid = true;
        let mut first = 0usize;
        while first < actions {
            let stop = ordered::end(first, actions);
            let mut part = 0.0_f64;
            for a in first..stop {
                let p = f64::cast_from(scores[row + (3 + a) * rows]);
                policy[row * actions + a] = p;
                valid = valid && p >= 0. && p <= 1.;
                part += p;
            }
            mass += part;
            first = stop;
        }
        let tolerance = if single { 1e-6_f64 } else { 1e-10_f64 };
        if state <= actions as u32 && (!valid || (mass - 1.).abs() > tolerance) {
            state = 0;
        }
        let start = 3 + 2 * actions + players;
        if single && state > 0 && state <= actions as u32 {
            // Match the CPU planner's normalization of widened policies.
            // Every input Q fits in f32, so the sum has ample headroom.
            for a in 0..actions {
                let i = row * actions + a;
                policy[i] /= mass;
            }
            for p in 0..players {
                let mut v = 0.0_f64;
                let mut first = 0.0_f64;
                let mut have = false;
                let mut constant = true;
                for a in 0..actions {
                    let w = policy[row * actions + a];
                    if w > 0. {
                        let offset = start + (1 + a) * players + p;
                        let q = f64::cast_from(scores[row + offset * rows]);
                        if !have {
                            first = q;
                            have = true;
                        }
                        constant = constant && q == first;
                        v += w * q;
                    }
                }
                // As in policy_mean, a constant coordinate is exact even
                // if rounding the probabilities changed their total mass.
                value[row * players + p] = if constant { first } else { v };
            }
        } else {
            for p in 0..players {
                value[row * players + p] = f64::cast_from(scores[row + (start + p) * rows]);
            }
        }
        status[row] = state;
    }
}

impl<F: crate::plan::Precision + Float> Source<'_, F> {
    fn improved(&self) -> Result<CudaDecisionBatch, Error> {
        let c = self.client;
        let policy = Buffer::allocate::<f64>(c, self.rows * self.actions);
        let value = Buffer::allocate::<f64>(c, self.rows * self.players);
        let status = Buffer::allocate::<u32>(c, self.rows);
        original::launch::<F>(
            c,
            CubeCount::Static(self.rows.div_ceil(128) as u32, 1, 1),
            CubeDim::new(c, 128),
            self.actions,
            self.players,
            self.result.arg(),
            self.scores.arg(),
            policy.arg(),
            value.arg(),
            status.arg(),
            F::SINGLE,
        );
        CudaDecisionBatch {
            scores: None,
            priced: None,
            client: c.clone(),
            actions: self.actions,
            players: self.players,
            policy,
            value,
        }
        .checked(status)
    }
}

impl<F: crate::plan::Precision + Float + CubeElement> CudaSearch<'_, F> {
    /// Run a fresh search and keep the original improved policies and all policy values on the GPU. The snapshot survives reuse of the workspace. Single-precision searches normalize the widened probabilities with a `1e-6` mass tolerance and recompute each player value in double precision. Each invocation reads one validation word per row.
    ///
    /// # Errors
    ///
    /// Rejects invalid transitions, non-finite results, and rows without a decision policy. A decision can have zero visits.
    pub fn run_decisions(&mut self) -> Result<CudaDecisionBatch, Error> {
        self.launch();
        self.source().improved()
    }
}

impl<
    M: crate::TypedDynamics<S>,
    S: crate::StateScalar + CubeElement,
    F: crate::plan::Precision + Float + CubeElement,
> CudaRollout<'_, M, F, S>
{
    /// As [`CudaSearch::run_decisions`] for a recurrent model.
    pub fn run_decisions(&mut self) -> Result<CudaDecisionBatch, Error> {
        self.launch();
        self.batch.source().improved()
    }
}

impl CudaForest {
    /// Retain the improved policy and policy values, including probabilities on unvisited moves. See [`crate::Forest::improved_decisions`]. Only one status word per row crosses to the host.
    ///
    /// # Errors
    ///
    /// As for [`CudaSearch::run_decisions`].
    pub fn improved_decisions(&self) -> Result<CudaDecisionBatch, Error> {
        if self.single {
            self.source::<f32>().improved()
        } else {
            self.source::<f64>().improved()
        }
    }
}

impl<F: crate::plan::Precision + Float> Source<'_, F> {
    fn shape(&self) -> (usize, usize, usize) {
        (self.rows, self.actions, self.players)
    }

    fn labels(&self, mask: &CudaTrainingMask, tolerance: f64) -> Result<CudaTrainingLabels, Error> {
        mask.convert::<F>(
            self.shape(),
            if F::SINGLE {
                tolerance
            } else {
                tolerance.min(1e-10)
            },
            self.scores,
            self.scores,
            Some(self.result),
        )
    }
}

impl sealed::Sealed for &CudaForest {}
impl CudaTrainingSource for &CudaForest {
    fn training_shape(&self) -> (usize, usize, usize) {
        (self.rows, self.actions, self.players)
    }

    fn training_labels(
        self,
        mask: &CudaTrainingMask,
        tolerance: f64,
    ) -> Result<CudaTrainingLabels, Error> {
        mask.validate(&self.client, self.training_shape(), tolerance)?;
        if self.single {
            self.source::<f32>().labels(mask, tolerance)
        } else {
            self.source::<f64>().labels(mask, tolerance)
        }
    }
}

impl<F: crate::plan::Precision + Float + CubeElement> sealed::Sealed for &mut CudaSearch<'_, F> {}
impl<F: crate::plan::Precision + Float + CubeElement> CudaTrainingSource
    for &mut CudaSearch<'_, F>
{
    fn training_shape(&self) -> (usize, usize, usize) {
        self.source().shape()
    }

    fn training_labels(
        self,
        mask: &CudaTrainingMask,
        tolerance: f64,
    ) -> Result<CudaTrainingLabels, Error> {
        mask.validate(self.source().client, self.training_shape(), tolerance)?;
        self.launch();
        self.source().labels(mask, tolerance)
    }
}

impl<
    M: crate::TypedDynamics<S>,
    S: crate::StateScalar + CubeElement,
    F: crate::plan::Precision + Float + CubeElement,
> sealed::Sealed for &mut CudaRollout<'_, M, F, S>
{
}
impl<
    M: crate::TypedDynamics<S>,
    S: crate::StateScalar + CubeElement,
    F: crate::plan::Precision + Float + CubeElement,
> CudaTrainingSource for &mut CudaRollout<'_, M, F, S>
{
    fn training_shape(&self) -> (usize, usize, usize) {
        self.batch.source().shape()
    }

    fn training_labels(
        self,
        mask: &CudaTrainingMask,
        tolerance: f64,
    ) -> Result<CudaTrainingLabels, Error> {
        mask.validate(self.batch.source().client, self.training_shape(), tolerance)?;
        self.launch();
        self.batch.source().labels(mask, tolerance)
    }
}
