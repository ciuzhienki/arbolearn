//! Use an entire CUDA warp for one recurrent edge.
use super::*;
use crate::Request;

/// Opt into a cooperative transition for a model that already implements
/// [`TypedDynamics`]. Call [`CudaModel::with_warp_dynamics`] to enable it.
///
/// All 32 lanes receive the same request and slices for one new edge.
/// Divide writes by `UNIT_POS_PLANE`. All lanes must reach every collective
/// and `sync_plane()` in the same order. Synchronize before reading outputs
/// written by other lanes. Different warps can visit different branches,
/// so do not synchronize across the block. Only lane zero's return value
/// sets the actor and discount.
///
/// State, reward and value start at zero and priors at −1. As in
/// [`TypedDynamics::predict`], report the player count for a chance node.
/// Use the same scalar types and mathematical transition in both versions.
#[cube]
pub trait WarpDynamics<S: StateScalar>: Send + Sync + 'static {
    #[allow(clippy::too_many_arguments)]
    fn predict_warp(
        request: Request,
        parameters: &[S],
        parent: &[S],
        child: &mut [S],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64);
}

// Store the monomorphized launcher only for opted-in models. Scalar
// implementations need no stub cooperative kernel or additional bounds.
type Run<M, F, S> = fn(&CudaRollout<'_, M, F, S>, usize);
// Keep the typed launch for to_f32, which shares the original state.
pub(super) type Launch<M, F, S> = (Run<M, F, S>, Run<M, f32, S>);

impl<
    M: TypedDynamics<S> + WarpDynamics<S>,
    S: StateScalar + CubeElement,
    F: Precision + Float + CubeElement,
> CudaModel<'_, M, F, S>
{
    /// Use [`WarpDynamics::predict_warp`] for new edges, including in
    /// bounded searches. Each warp descends one tree. This is useful for
    /// wide states with independent outputs. Measure both schedules on
    /// the intended batch. Narrow transitions often prefer a single thread.
    #[must_use]
    pub fn with_warp_dynamics(mut self) -> Self {
        self.schedule = None;
        self.projection_limit = Projections::Limit(0);
        self.user_warp = Some((
            |batch, warps| batch.launch_warp::<kernel::warp::User<M>, S>(warps, 0),
            |batch, warps| batch.launch_warp::<kernel::warp::User<M>, S>(warps, 0),
        ));
        self
    }
}
