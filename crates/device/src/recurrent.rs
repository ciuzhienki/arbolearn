//! A recurrent Rust model with one cached vector per expanded node.
//! Compile the same implementation into the CUDA kernel with
//! `#[cfg_attr(feature = "cuda", cube)]` on the [`Dynamics`] implementation.

use crate::{Config, Error, Outcome, PackedTable, Root, Table, plan::Plan, table::size};
#[cfg(feature = "cuda")]
use cubecl::prelude::*;
use std::marker::PhantomData;
use std::sync::Arc;
mod batch;
mod scalar;
#[cfg(not(feature = "cuda"))]
pub(crate) use scalar::Numeric;
pub(crate) use scalar::Projection;
pub use scalar::StateScalar;
mod precision;
pub use batch::{BatchedModel, CallbackError, Expansion, Transition};
pub(crate) use precision::{Dispatch, Engine};
mod host;
pub(crate) use host::HostStep;
pub use host::{HostBatch, HostDynamics};
mod materialize;
pub use materialize::MaterializeError;
mod replies;
pub(crate) use replies::Replies;
pub use replies::TransitionBatch;

/// Inputs for one expansion. Every parent is live and the action is legal.
/// For a reproducible simulation call
/// `rollout::stream(request.rollout_seed, request.row, request.visit)`.
/// Both indices refer to the original search even in bounded batches.
#[cfg_attr(feature = "cuda", derive(CubeType))]
#[cfg_attr(feature = "cuda", expand(derive(Clone, Copy)))]
#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub row: usize,
    pub visit: u32,
    pub action: usize,
    /// The simulation key for this search, from [`Config::rollout_seed`].
    pub rollout_seed: u32,
}

/// Scalar dynamics with model parameters and state in their original representation. The transition has the same contract as [`Dynamics`].
/// No state element passes through the precision of the tree statistics.
/// Every [`Dynamics`] implementation also implements `TypedDynamics<f64>`.
/// The model controls the reward and value coordinates as usual. Keep integer masks in `S` and write only the resulting statistics as `f64`.
///
/// ```
/// # #[cfg(feature = "cuda")]
/// # use cubecl::prelude::*;
/// use arbolearn_device::{Config, Prediction, Recurrent, Request, Root, TypedDynamics};
///
/// struct LastBit;
/// #[cfg_attr(feature = "cuda", cube)]
/// impl TypedDynamics<u64> for LastBit {
///     fn predict(
///         r: Request, _params: &[u64], state: &[u64], _child: &mut [u64],
///         reward: &mut [f64], _value: &mut [f64], _priors: &mut [f64],
///     ) -> (usize, f64) {
///         if r.action as u64 == (state[0] & 1u64) {
///             reward[0] = 1.;
///         }
///         (0usize, 0.)
///     }
/// }
///
/// let input = Prediction {
///     state: vec![u64::MAX], player: 0, chance: false, value: vec![0.],
///     priors: vec![Some(1.); 2],
/// };
/// let game = Recurrent::<LastBit, f64, u64>::typed(&[input], vec![])?;
/// let tree = game.into_f32()?;
/// let actions = tree.search_actions(&[Root::new(0)], Config::default(), 1)?;
/// assert_eq!(actions, [1]);
/// # Ok::<(), arbolearn_device::Error>(())
/// ```
#[cfg_attr(feature = "cuda", cube)]
pub trait TypedDynamics<S: StateScalar>: Send + Sync + 'static {
    #[allow(clippy::too_many_arguments)]
    fn predict(
        request: Request,
        parameters: &[S],
        parent: &[S],
        child: &mut [S],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64);
}

#[cfg_attr(feature = "cuda", cube)]
impl<M: Dynamics> TypedDynamics<f64> for M {
    fn predict(
        request: Request,
        parameters: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        M::step(request, parameters, parent, child, reward, value, priors)
    }
}

/// Rules or a small learned transition compiled into search. Write the child state, reward, value, and priors. Slices have the widths declared by the initial predictions.
/// State, reward, and value start at zero, priors at -1 (unavailable). A legal slot has nonnegative mass. All unavailable slots indicate a terminal.
///
/// Each expanded edge is cached. A [rollout](crate::rollout) can estimate its leaf value. For repeated draws of an environmental outcome, add an explicit chance node so the tree can visit all supported outcomes.
///
/// Return the next player index and edge discount. Return `value.len()` for a chance node and enable [`Recurrent::with_chance`] before searching. Do not swap the order of the value coordinates when the next player changes.
#[cfg_attr(feature = "cuda", cube)]
pub trait Dynamics: Send + Sync + 'static {
    #[allow(clippy::too_many_arguments)]
    fn step(
        request: Request,
        parameters: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64);
}

mod prediction;
pub use prediction::Prediction;

#[derive(Clone, Copy)]
pub(crate) enum Projections {
    Auto,
    Limit(usize),
}

impl Projections {
    // Only the automatic cache has this bound. `reserve_projections` checks explicit limits against the actual parent counts.
    pub(crate) fn cpu_limit(self, width: usize, depth: Option<u32>) -> usize {
        if let Self::Limit(n) = self {
            return n;
        }
        // At depth one only the root can have children. A cached projection also lets horizon leaves skip their policy head.
        let slots = if depth == Some(1) {
            1
        } else if width >= 32 || (cfg!(target_arch = "aarch64") && width >= 16) {
            128
        } else {
            return 0;
        };
        // A block of eight trees adds at most 2 MiB on one CPU worker.
        const WORDS: usize = 256 * 1024 / size_of::<f64>();
        slots.min(WORDS / width.max(1))
    }
}

#[test]
fn automatic_cache_is_bounded_and_explicit_limits_survive() {
    let auto = Projections::Auto;
    for width in [8, 15, 16, 31, 32, 64, 256, 511, 512, 1024, 4096, 65536] {
        let slots = auto.cpu_limit(width, None);
        assert!(slots <= 128);
        assert!(slots * width * size_of::<f64>() <= 256 * 1024);
        assert_eq!(auto.cpu_limit(width, Some(1)), usize::from(width <= 32768));
        for n in [0, 1, 127, usize::MAX] {
            assert_eq!(Projections::Limit(n).cpu_limit(width, None), n);
        }
    }
    assert_eq!(auto.cpu_limit(256, None), 128);
    assert_eq!(auto.cpu_limit(512, None), 64);
    assert_eq!(auto.cpu_limit(8, Some(1)), 1);
}

// A packed latent matrix may have a leading padding word before gamma.
// Only the logical parameters are visible to the model and CUDA uploads.
pub(crate) struct Parameters<S = f64> {
    pub(crate) storage: Vec<S>,
    pub(crate) start: usize,
}

impl<S> std::ops::Deref for Parameters<S> {
    type Target = [S];

    fn deref(&self) -> &[S] {
        self.storage.split_at(self.start).1
    }
}

#[cfg(feature = "cuda")]
impl<S: Copy> Parameters<S> {
    pub(crate) fn into_vec(self: Arc<Self>) -> Vec<S> {
        match Arc::try_unwrap(self) {
            Ok(mut unique) => {
                unique.storage.drain(..unique.start);
                unique.storage
            }
            Err(shared) => shared.to_vec(),
        }
    }
}

/// Reuse the same initial predictions, model, and parameters with different root choices, exclusions, and budgets. [`Root::state`] indexes the initial predictions.
///
/// `F` controls the search statistics. `S` stores the model state and parameters independently. Use [`Recurrent::typed`] for a model that keeps integers or single-precision features throughout search.
pub struct Recurrent<M, F = f64, S = f64> {
    pub(crate) table: PackedTable<F>,
    pub(crate) initial: Vec<S>,
    pub(crate) parameters: Arc<Parameters<S>>,
    // Only `from_latent` validates the layout needed to share work between siblings.
    pub(crate) projection_limit: Option<Projections>,
    pub(crate) grouped: Option<bool>,
    pub(crate) host_step: Option<HostStep<S>>,
    pub(crate) shared_roots: bool,
    marker: PhantomData<M>,
}

fn encode<'a, S: StateScalar>(
    states: impl ExactSizeIterator<Item = &'a [S]>,
    width: usize,
) -> Result<Vec<S>, Error> {
    encode_with(states, width, |x| {
        x >= S::min_value() && x <= S::max_value()
    })
}

pub(crate) fn encode_with<'a, T: Copy + 'a>(
    states: impl ExactSizeIterator<Item = &'a [T]>,
    width: usize,
    valid: impl Fn(T) -> bool,
) -> Result<Vec<T>, Error> {
    if width == 0 {
        return Err(Error::Dimensions);
    }
    let mut initial = Vec::with_capacity(size(states.len(), width)?);
    for (state, input) in states.enumerate() {
        if input.len() != width || !input.iter().copied().all(&valid) {
            return Err(Error::Model { state });
        }
        initial.extend_from_slice(input);
    }
    Ok(initial)
}

// A validated model may have shape-dependent parameters and kernels.
// Only the number of initial states may change between predictions.
pub(crate) fn rebind<F: crate::table::Snapshot, S: StateScalar>(
    previous: &PackedTable<F>,
    width: usize,
    inputs: &[Prediction<Vec<S>>],
) -> Result<(PackedTable<F>, Vec<S>), Error> {
    let first = inputs.first().ok_or(Error::Dimensions)?;
    if first.state.len() != width
        || first.value.len() != previous.players
        || first.priors.len() != previous.actions
    {
        return Err(Error::Dimensions);
    }
    let initial = encode(inputs.iter().map(|x| x.state.as_slice()), width)?;
    let mut table = crate::table::Draft::new(Table::predictions(inputs)?)?.finish()?;
    table.compensated = previous.compensated;
    table.state_bytes = previous.state_bytes;
    table.stochastic |= previous.stochastic;
    Ok((table, initial))
}

impl<M: TypedDynamics<S>, F: crate::table::Snapshot, S: StateScalar> Recurrent<M, F, S> {
    /// Start from new predictions with the same immutable dynamics and search precision. Both models share the original parameters.
    /// The number of rows can change. Keep the state encoding and action order unchanged.
    ///
    /// # Errors
    ///
    /// Requires the same state width, player count, and slot count.
    /// Predictions must pass the original checks at this tree precision.
    pub fn rebind(&self, inputs: &[Prediction<Vec<S>>]) -> Result<Self, Error> {
        let width = self.initial.len() / self.table.states();
        let (table, initial) = rebind(&self.table, width, inputs)?;
        Ok(Self {
            table,
            initial,
            parameters: self.parameters.clone(),
            projection_limit: self.projection_limit,
            grouped: self.grouped,
            host_step: self.host_step,
            shared_roots: self.shared_roots,
            marker: PhantomData,
        })
    }
}

pub(crate) fn check_parameters<S: StateScalar>(parameters: &[S]) -> Result<(), Error> {
    size(parameters.len(), 1)?;
    if !parameters
        .iter()
        .all(|&x| x >= S::min_value() && x <= S::max_value())
    {
        return Err(Error::Config);
    }
    Ok(())
}

impl<M: Dynamics> Recurrent<M> {
    /// Parameters can be empty. State vectors and parameters must contain only finite numbers.
    pub fn new(inputs: &[Prediction], parameters: Vec<f64>) -> Result<Self, Error> {
        Self::typed(inputs, parameters)
    }
}

impl<S: StateScalar, M: TypedDynamics<S>> Recurrent<M, f64, S> {
    /// Compile a [`TypedDynamics`] model without changing its state representation. Each root must have the same nonzero state width.
    /// Floating-point states and parameters must be finite.
    pub fn typed(inputs: &[Prediction<Vec<S>>], parameters: Vec<S>) -> Result<Self, Error> {
        let width = inputs.first().ok_or(Error::Dimensions)?.state.len();
        if width == 0 {
            return Err(Error::Dimensions);
        }
        check_parameters(&parameters)?;
        let initial = encode(inputs.iter().map(|x| x.state.as_slice()), width)?;
        Ok(Self::from_inputs(
            Table::predictions(inputs)?,
            initial,
            Arc::new(Parameters {
                storage: parameters,
                start: 0,
            }),
            None,
        ))
    }

    pub(crate) fn from_inputs(
        mut table: Table,
        initial: Vec<S>,
        parameters: Arc<Parameters<S>>,
        projection_limit: Option<Projections>,
    ) -> Self {
        table.state_bytes = size_of_val(initial.as_slice()) / table.states();
        Self {
            table,
            initial,
            parameters,
            projection_limit,
            grouped: None,
            host_step: None,
            shared_roots: false,
            marker: PhantomData,
        }
    }

    /// Round the root predictions and search tree to single precision. Keep the model parameters, latent states, and dynamics interface unchanged.
    /// Results widen back to `f64` as for [`crate::F32Table`].
    ///
    /// # Errors
    ///
    /// As for [`Table::to_f32`]. If a later prediction overflows the tree precision or rounds a positive normalized prior to zero, the error identifies the original row.
    pub fn into_f32(self) -> Result<Recurrent<M, f32, S>, Error> {
        Ok(Recurrent {
            table: crate::table::Draft::new(self.table)?.finish()?,
            initial: self.initial,
            parameters: self.parameters,
            projection_limit: self.projection_limit,
            grouped: self.grouped,
            host_step: self.host_step,
            shared_roots: self.shared_roots,
            marker: PhantomData,
        })
    }
}

impl<M, S> Recurrent<M, f32, S> {
    /// Carry a residual per deterministic edge as in [`crate::F32Table::with_compensated_backups`].
    #[must_use]
    pub fn with_compensated_backups(mut self) -> Self {
        self.table = self.table.with_compensated_backups();
        self
    }
}

impl<M, F, S> Recurrent<M, F, S> {
    /// Let deterministic CPU searches solve identical starting states once.
    ///
    /// Enable only when predictions for equal parents and actions are independent of row, random stream, request order, and grouping. Each distinct root keeps its first original row number. Results and errors use caller order.
    /// A forest, a noisy call, a mask, or any per-row budget always keeps independent trees. The CUDA schedule is unchanged.
    ///
    /// Off by default for custom models, including stochastic rollouts.
    /// The built-in affine and latent constructors enable it.
    #[must_use]
    pub fn with_shared_roots(mut self, enabled: bool) -> Self {
        self.shared_roots = enabled;
        self
    }

    /// Enable probability-weighted backup for chance nodes below decision roots.
    /// Automatic if any initial prediction is a chance node.
    pub fn with_chance(mut self) -> Self {
        self.table.stochastic = true;
        self
    }

    pub(crate) fn workspace(&self, plan: &Plan) -> Result<(usize, usize), Error> {
        let width = self.initial.len() / self.table.states();
        Ok((size(width, plan.parents())?, width))
    }
}

impl<M: TypedDynamics<S>, F: Engine, S: StateScalar> Recurrent<M, F, S> {
    /// Run a fresh batch on CPU with the same expansion and backup as the CUDA kernel.
    pub fn search(&self, roots: &[Root], config: Config) -> Result<Vec<Outcome>, Error> {
        self.search_parallel(roots, config, 1)
    }

    /// Distribute independent trees over up to `workers` CPU threads. [`Request::row`] keeps its original batch index. Zero workers is invalid.
    pub fn search_parallel(
        &self,
        roots: &[Root],
        config: Config,
        workers: usize,
    ) -> Result<Vec<Outcome>, Error> {
        F::execute(self, roots, config, workers)
    }

    /// Return only [`Columns::action`](crate::Columns::action), in row order. A missing decision maps to -1. This checks the same transitions and numerical results as [`Self::search_parallel`] without collecting the other columns.
    pub fn search_actions(
        &self,
        roots: &[Root],
        config: Config,
        workers: usize,
    ) -> Result<Vec<i64>, Error> {
        F::execute(self, roots, config, workers)
    }

    /// As [`Self::search_parallel`], writing directly into contiguous [`crate::Columns`].
    pub fn search_columns(
        &self,
        roots: &[Root],
        config: Config,
        workers: usize,
    ) -> Result<crate::Columns, Error> {
        F::execute(self, roots, config, workers)
    }

    /// As [`Self::search_columns`], keeping the visited trees for repeated [`crate::Forest::revalue`] calls. This retains the tree workspaces for all blocks.
    pub fn search_forest(
        &self,
        roots: &[Root],
        config: Config,
        workers: usize,
    ) -> Result<crate::Forest, Error> {
        F::execute(self, roots, config, workers)
    }
}
