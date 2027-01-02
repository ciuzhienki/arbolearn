//! A bank of linear predictors with intercepts, one per discrete action.

use crate::{Dynamics, Error, Prediction, Recurrent, Request, table::size};
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

/// Single-agent dynamics and a policy and value head. Use [`Recurrent::from_affine`] to construct and validate a model. The same parameters run in the CPU and CUDA search kernels.
pub struct Affine;

impl Recurrent<Affine> {
    /// Prepare a controller with `D` features and `A` legal actions. All matrices are flat in row-major order, including the final bias row.
    ///
    /// - `discounts` has `A` effective edge discounts. Zero pays the immediate reward and ends the path.
    /// - `transitions` holds one `(D+1) × (D+1)` matrix per action. Multiplying `[state..., 1]` on the left returns `[next_state..., reward]`.
    /// - `head` is a `(D+1) × (A+1)` matrix. Multiplying `[state..., 1]` on the left gives `[logits..., value]` at any live decision. All-zero coefficients give a uniform prior and zero bootstrap.
    ///
    /// On AArch64, wide models can group CPU evaluations within a
    /// worker. Small blocks use the inline path. Force either schedule
    /// with [`Recurrent::with_host_batch`] when tuning a workload.
    ///
    /// A fitted [`arbolearn::rl::linear::Linear`] with a constant last input already has the required layout. Use `weights().as_flattened()` on each predictor. For nonlinear dynamics or state-dependent legal actions, implement [`Dynamics`].
    ///
    /// # Errors
    ///
    /// Requires nonempty, compatible shapes, finite coefficients and states, valid discounts, and representable initial predictions. Arithmetic errors in simulated states fail the affected search.
    ///
    /// ```
    /// use arbolearn_device::{Recurrent, Config, Root};
    /// // Wait for a higher price or sell now. Future sales are discounted.
    /// let wait = [1., 0., 1., 0.];
    /// let sell = [0., 1., 0., 0.];
    /// let head = [0., 0., 1., 0., 0., 0.];
    /// let model = Recurrent::from_affine(&[[1.], [8.]], &[wait, sell].concat(), &[0.75, 0.], &head)?;
    /// let out = model.search(&[Root::new(0), Root::new(1)], Config { budget: 2, max_depth: Some(1), ..Default::default() })?;
    /// assert_eq!((out[0].action, out[1].action), (Some(0), Some(1)));
    /// # Ok::<(), arbolearn_device::Error>(())
    /// ```
    pub fn from_affine(
        states: &[impl AsRef<[f64]>],
        transitions: &[f64],
        discounts: &[f64],
        head: &[f64],
    ) -> Result<Self, Error> {
        let d = states.first().ok_or(Error::Dimensions)?.as_ref().len();
        let a = discounts.len();
        let n = d + 1;
        if d == 0
            || a == 0
            || transitions.len() != size(size(a, n)?, n)?
            || head.len() != size(n, a + 1)?
        {
            return Err(Error::Dimensions);
        }
        size(states.len(), d)?;
        size(states.len(), a)?;
        let count = size(1, a + transitions.len() + head.len())?;
        if discounts.iter().any(|d| !(0.0..=1.).contains(d))
            || !transitions.iter().chain(head).all(|w| w.is_finite())
        {
            return Err(Error::Config);
        }
        let mut parameters = Vec::with_capacity(count);
        parameters.extend_from_slice(discounts);
        parameters.extend_from_slice(transitions);
        parameters.extend_from_slice(head);
        let mut inputs = Vec::with_capacity(states.len());
        for (state, x) in states.iter().enumerate() {
            let x = x.as_ref();
            let mut priors = vec![0.; a];
            let mut value = [0.];
            if x.len() != d
                || !x.iter().all(|v| v.is_finite())
                || !decision(head, 0, x, &mut value, &mut priors)
            {
                return Err(Error::Model { state });
            }
            inputs.push(Prediction {
                state: x.to_vec(),
                player: 0,
                chance: false,
                value: value.to_vec(),
                priors: priors.into_iter().map(Some).collect(),
            });
        }
        let mut model = Self::new(&inputs, parameters)?;
        if cfg!(target_arch = "aarch64")
            && let Some(minimum) = batch::minimum(d, a)
        {
            model.host_step = Some(crate::recurrent::HostStep {
                run: <Affine as crate::HostDynamics<f64>>::predict_batch,
                minimum,
            });
        }
        Ok(model.with_shared_roots(true))
    }
}

mod batch;
mod host;
use host::project;

// CubeCL uses the device expansion while native calls, including
// preparation of CUDA roots, use the vectorizable host loop.
#[cfg(feature = "cuda")]
mod project {
    use super::*;
    pub(super) use scalar::expand;
    #[cube]
    pub(super) fn scalar(weights: &[f64], base: usize, x: &[f64], out: &mut [f64]) -> f64 {
        let n = out.len();
        let width = n + 1;
        let mut tail = 0.0_f64;
        for j in 0..n {
            out[j] = 0.0;
        }
        for i in 0..x.len() {
            let row = base + i * width;
            for j in 0..n {
                out[j] += x[i] * weights[row + j];
            }
            tail += x[i] * weights[row + n];
        }
        let bias = base + x.len() * width;
        for j in 0..n {
            out[j] += weights[bias + j];
        }
        tail + weights[bias + n]
    }
}

#[cfg_attr(feature = "cuda", cube)]
fn decision(
    weights: &[f64],
    base: usize,
    x: &[f64],
    value: &mut [f64],
    priors: &mut [f64],
) -> bool {
    value[0] = project(weights, base, x, priors);
    let valid = crate::nn::exponentiate(priors, false);
    valid && value[0].abs() <= f64::MAX
}

// Recurrent::new can supply arbitrary data. Check lengths by division
// before forming matrix offsets, even for a terminating action.
#[cfg_attr(feature = "cuda", cube)]
fn matrix_rows(
    weights: usize,
    d: usize,
    child: usize,
    a: usize,
    k: usize,
    players: usize,
) -> usize {
    let mut count = 0usize;
    if k < a && d > 0 && child == d && players == 1 && weights > a.max(d) {
        let n = d + 1;
        let body = weights - a;
        let rows = body / n;
        if rows * n == body && rows > a {
            // The head uses a + 1 rows. Since a < rows, a * n fits
            // whenever the checked body does, even for malformed input.
            let matrices = rows - a - 1;
            if a * n == matrices {
                count = matrices;
            }
        }
    }
    count
}

#[test]
fn matrix_rows_checks_sizes_before_forming_offsets() {
    let rows = |len, d, a| matrix_rows(len, d, d, a, 0, 1);
    // With one feature each action adds one discount, four transition
    // coefficients and two policy weights. The value head adds two more.
    let actions = (usize::MAX - 2) / 7;
    let len = 7 * actions + 2;
    assert_eq!(rows(len, 1, actions), 2 * actions);
    assert_eq!(rows(len - 1, 1, actions), 0);
    assert_eq!(rows(len - 2, 1, actions), 0);
    // Neither the bias stride nor the proposed action bank may wrap.
    assert_eq!(rows(usize::MAX, usize::MAX, 1), 0);
    let half = usize::MAX / 2;
    assert_eq!(rows(usize::MAX, half, half), 0);
}

#[cfg_attr(feature = "cuda", cube)]
fn column(weights: &[f64], base: usize, x: &[f64], stride: usize, j: usize) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..x.len() {
        sum += x[i] * weights[base + i * stride + j];
    }
    sum + weights[base + x.len() * stride + j]
}

#[cfg_attr(feature = "cuda", cube)]
impl Dynamics for Affine {
    fn step(
        request: Request,
        weights: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        let d = parent.len();
        let a = priors.len();
        let k = request.action;
        let mut discount = 2.0_f64;
        let matrices = matrix_rows(weights.len(), d, child.len(), a, k, value.len());
        if matrices > 0 && reward.len() == 1 {
            let n = d + 1;
            let base = a + k * n * n;
            discount = weights[k];
            if discount == 0.0 {
                reward[0] = column(weights, base, parent, n, d);
            } else {
                reward[0] = project(weights, base, parent, child);
                if !decision(weights, a + matrices * n, &*child, value, priors) {
                    discount = -1.0;
                }
            }
        }
        (0, discount)
    }
}

// Split output columns, leaving the sum for each coordinate in input
// order. The final column carries either the reward or the state value.
#[cfg(feature = "cuda")]
#[cube]
fn project_warp(weights: &[f64], base: usize, x: &[f64], out: &mut [f64], tail: &mut [f64]) {
    let width = out.len() + 1;
    let mut j = UNIT_POS_PLANE as usize;
    while j < width {
        let y = column(weights, base, x, width, j);
        if j < out.len() {
            out[j] = y;
        } else {
            tail[0] = y;
        }
        j += 32;
    }
    sync_plane();
}

#[cfg(feature = "cuda")]
#[cube]
impl crate::cuda::WarpDynamics<f64> for Affine {
    fn predict_warp(
        request: Request,
        weights: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        let d = parent.len();
        let a = priors.len();
        let k = request.action;
        let mut discount = 2.0_f64;
        let matrices = matrix_rows(weights.len(), d, child.len(), a, k, value.len());
        if matrices > 0 && reward.len() == 1 {
            let n = d + 1;
            let base = a + k * n * n;
            discount = weights[k];
            if discount == 0.0 {
                if UNIT_POS_PLANE == 0 {
                    reward[0] = column(weights, base, parent, n, d);
                }
            } else {
                project_warp(weights, base, parent, child, reward);
                project_warp(weights, a + matrices * n, &*child, priors, value);
                if UNIT_POS_PLANE == 0 {
                    let valid = crate::nn::exponentiate(priors, false);
                    if !valid || value[0].abs() > f64::MAX {
                        discount = -1.0;
                    }
                }
            }
        }
        (0usize, discount)
    }
}
