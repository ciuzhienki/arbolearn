//! Start new searches from root predictions on the active CUDA stream.
//! Root generation reuses the expansion reply buffers. Only the initial
//! states and the normalized table need to survive the first round.

use super::{storage::Layout, *};
use crate::RootPolicy;

/// Fixed dimensions of one [live CUDA batch](CudaLiveSearch). Use
/// [`Self::new`] for deterministic transitions with ordinary backups.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaLiveShape {
    /// Number of simultaneous roots.
    pub rows: usize,
    /// Scalar elements per root or child state.
    pub state_width: usize,
    /// Number of utility components in fixed player order.
    pub players: usize,
    /// Number of action slots per node, including unavailable slots.
    pub actions: usize,
    /// Permit chance nodes in the root and child predictions.
    pub stochastic: bool,
    /// Request compensated backups for deterministic multi-step f32 trees.
    pub compensated: bool,
}

impl CudaLiveShape {
    /// Dimensions must all be nonzero when preparing a search.
    #[must_use]
    pub const fn new(rows: usize, state_width: usize, players: usize, actions: usize) -> Self {
        Self {
            rows,
            state_width,
            players,
            actions,
            stochastic: false,
            compensated: false,
        }
    }

    fn layout<F: Precision, S>(self, config: Config) -> Result<(Plan, Layout), Error> {
        let Self {
            rows,
            state_width,
            players,
            actions,
            stochastic,
            compensated,
        } = self;
        if state_width == 0 {
            return Err(Error::Dimensions);
        }
        size(rows, state_width)?;
        let plan = Plan::live::<F>(
            plan::Shape {
                actions,
                players,
                stochastic,
                compensated,
                state_bytes: state_width
                    .checked_mul(size_of::<S>())
                    .ok_or(Error::Dimensions)?,
            },
            rows,
            config,
        )?;
        let layout = Layout::new(&plan, rows, state_width, players, actions)?;
        Ok((plan, layout))
    }
}

/// Row-major outputs for one device root predictor. Write every actor.
/// All other outputs start at their documented defaults before each
/// call. Launch on [`Self::client`] before returning from the callback.
#[non_exhaustive]
pub struct CudaLiveRoots<'a, S = f64> {
    /// Client shared with all expansions and returned actions.
    pub client: &'a Client,
    /// Absolute decision index in [indexed sampling](CudaLiveSearch::sample_from).
    /// `None` means that draws repeat for each call.
    pub turn: Option<u32>,
    /// Key passed to the model for this decision.
    pub rollout_seed: u32,
    /// Finite state vectors. Initially zero.
    pub state: CudaRows<'a, S>,
    /// Player index, or the player count for a chance node. Required
    /// even when all actions are unavailable.
    pub actor: CudaRows<'a, u32>,
    /// Value vectors in fixed player order. Initially zero.
    pub value: CudaRows<'a, f64>,
    /// Nonnegative mass or -1 for an unavailable action. Initially -1.
    pub prior: CudaRows<'a, f64>,
    /// Set nonzero to exclude a slot at the root only. Initially zero.
    pub exclude: CudaRows<'a, u32>,
    /// Per-row budget, initialized and clipped to [`Config::budget`].
    pub budget: CudaRows<'a, u32>,
}

/// A reusable CUDA search whose state, predictions, legal moves, and
/// per-row budgets can change between calls without a host round trip.
/// `F` controls tree precision and `S` the state encoding. Only shapes
/// and the search configuration are required at construction.
///
/// Each call builds new trees. A [`CudaActions`] column from one call
/// can feed the root callback of the next. Use the same client, test
/// the encoded word before indexing, and preserve failed rows. A new
/// valid prediction resets a row even if its previous search failed.
///
/// The allocation and callback count cover the largest requested
/// budget. The default repeats both root noise and simulation streams
/// on every call. Use [`Self::sample_from`] to vary them by decision.
pub struct CudaLiveSearch<F: Clone = f64, S = f64> {
    pub(super) search: CudaBatchSearch<'static, F, S>,
    pub(super) exclude: Buffer,
    config: Config,
    turn: Option<u32>,
}

impl<F: Precision + Float + CubeElement, S: Numeric + CubeElement> CudaLiveSearch<F, S> {
    /// Reserve a device batch for a sequence of root predictions.
    ///
    /// # Errors
    ///
    /// Rejects invalid configurations, zero dimensions and excessive
    /// capacities. Requires a usable CUDA device.
    pub fn new(device: usize, shape: CudaLiveShape, config: Config) -> Result<Self, Error> {
        let (plan, layout) = shape.layout::<F, S>(config)?;
        let CudaLiveShape {
            rows,
            players,
            actions,
            ..
        } = shape;
        let client = cubecl::Device::Cuda(CudaDevice { index: device }).client();
        let exclude = Buffer::allocate::<u32>(&client, layout.priors);
        let initial = Buffer::allocate::<S>(&client, layout.exchange);
        let input = table::Bindings {
            index: Cow::Owned(Buffer::allocate::<u32>(&client, size(rows, 2 + actions)?)),
            weights: Cow::Owned(Buffer::allocate::<F>(&client, layout.priors)),
            values: Cow::Owned(Buffer::allocate::<F>(&client, layout.payoffs)),
            // Recurrent roots have no stored transitions.
            data: Cow::Owned(Buffer::allocate::<F>(&client, 1)),
            client,
            players,
            actions,
        };
        let batch = input.allocate(plan, rows);
        let search = CudaBatchSearch::new(batch, Cow::Owned(initial), 0, layout)?;
        Ok(Self {
            search,
            exclude,
            config,
            turn: None,
        })
    }

    /// Bytes for this search including inputs and callback planes.
    /// Allow four additional bytes per row for each retained action
    /// column, plus model memory and allocator overhead.
    ///
    /// # Errors
    ///
    /// Checks the same dimensions and configuration as [`Self::new`].
    pub fn workspace_bytes(shape: CudaLiveShape, config: Config) -> Result<usize, Error> {
        let (plan, x) = shape.layout::<F, S>(config)?;
        let keys = size(shape.rows, 2 + shape.actions)? as u64 + x.priors as u64;
        let reals = x.priors as u64 + x.payoffs as u64 + 1;
        let extra = x.bytes::<S>(shape.rows)
            + size_of::<S>() as u64 * x.exchange as u64
            + size_of::<F>() as u64 * reals
            + size_of::<u32>() as u64 * keys;
        workspace::bytes::<F>(&plan, extra)
    }

    /// Draw fresh noise and simulation streams on each decision,
    /// starting at `turn`. Calling this again replays any turn.
    /// The index advances when root generation succeeds, including
    /// inside a [sequence](Self::submit_sequence). An expansion error
    /// still consumes that index. Indices wrap after `u32::MAX`.
    ///
    /// Use [`crate::rollout::root_seed`] and [`crate::rollout::turn_seed`]
    /// for the same random words in a host search. Logarithms may round
    /// differently on the two devices.
    ///
    /// # Errors
    ///
    /// Rejects a Gumbel scale too large to represent every draw in
    /// the selected tree precision.
    pub fn sample_from(&mut self, turn: u32) -> Result<(), Error> {
        // The largest open01 sample is 1 - 2^-53. Its Gumbel quantile
        // is below 37. The lower endpoint has smaller magnitude.
        if !<F as Precision>::round(self.config.gumbel_scale * 37.).is_finite() {
            return Err(Error::Config);
        }
        self.turn = Some(turn);
        Ok(())
    }

    /// The maximum number of expansion batches after root generation.
    pub fn rounds(&self) -> usize {
        self.search.rounds()
    }

    /// Generate new roots, expand, and queue an independent device
    /// action column. No outputs need to reach the host.
    ///
    /// # Errors
    ///
    /// Callback errors abort the search immediately. Invalid device
    /// predictions set [`CudaActions::TRANSITION`] on the affected row.
    pub fn submit_actions<E>(
        &mut self,
        root: impl FnOnce(&CudaLiveRoots<'_, S>) -> Result<(), E>,
        predict: impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
    ) -> Result<CudaActions, CallbackError<E>> {
        self.bind(root)?;
        self.search.submit_actions(predict)
    }

    /// As [`Self::submit_actions`], reading all result columns to the host.
    ///
    /// # Errors
    ///
    /// Reports predictor errors and the first invalid row in batch order.
    pub fn run_columns<E>(
        &mut self,
        root: impl FnOnce(&CudaLiveRoots<'_, S>) -> Result<(), E>,
        predict: impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
    ) -> Result<Columns, CallbackError<E>> {
        self.bind(root)?;
        self.search.run_columns(predict)
    }

    /// Generate roots and retain the resulting trees for reanalysis.
    ///
    /// # Errors
    ///
    /// Reports predictor errors. The first read of the forest checks
    /// per-row search errors.
    pub fn into_forest<E>(
        mut self,
        root: impl FnOnce(&CudaLiveRoots<'_, S>) -> Result<(), E>,
        predict: impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
    ) -> Result<CudaForest, CallbackError<E>> {
        self.bind(root)?;
        self.search.into_forest(predict)
    }

    pub(super) fn bind<E>(
        &mut self,
        root: impl FnOnce(&CudaLiveRoots<'_, S>) -> Result<(), E>,
    ) -> Result<(), CallbackError<E>> {
        use kernel::model::round::live;
        let s = &mut self.search;
        let b = &s.batch;
        let cfg = self.config;
        s.rollout_seed = crate::rollout::turn_seed(cfg.rollout_seed, self.turn.unwrap_or(0));
        let n = b.rows;
        let c = &b.model.client;
        let count = || CubeCount::Static(n.div_ceil(64) as u32, 1, 1);
        let dim = || CubeDim::new(c, 64);
        // The first drive overwrites visit, actor, value and prior only
        // after it has read the normalized root planes and the budget.
        live::clear::launch::<S>(
            c,
            count(),
            dim(),
            cfg.budget,
            s.rollout_seed,
            b.params.arg(),
            s.initial.arg(),
            s.actor.arg(),
            s.value.arg(),
            s.prior.arg(),
            self.exclude.arg(),
            s.visits.arg(),
        );
        root(&CudaLiveRoots {
            client: c,
            turn: self.turn,
            rollout_seed: s.rollout_seed,
            state: CudaRows::new(&s.initial, n),
            actor: CudaRows::new(&s.actor, n),
            value: CudaRows::new(&s.value, n),
            prior: CudaRows::new(&s.prior, n),
            exclude: CudaRows::new(&self.exclude, n),
            budget: CudaRows::new(&s.visits, n),
        })
        .map_err(CallbackError::Model)?;
        if let Some(turn) = self.turn {
            if cfg.gumbel_scale > 0. {
                noise::fill::launch::<F>(
                    c,
                    count(),
                    dim(),
                    crate::rollout::root_seed(cfg.seed, turn, 0),
                    cfg.gumbel_scale,
                    n,
                    b.reals.arg(),
                );
            }
            self.turn = Some(turn.wrapping_add(1));
        }
        let cap = match cfg.root {
            Some(RootPolicy::Halving { candidates }) => candidates,
            _ => 0,
        };
        let flags = u32::from(self.config.search_single_action)
            | (u32::from(self.config.root.is_none()) << 1);
        let launch = if F::SINGLE {
            kernel::single::model::round::live::pack::launch::<S>
        } else {
            live::pack::launch::<S>
        };
        launch(
            c,
            count(),
            dim(),
            self.config.budget,
            cap,
            flags,
            s.initial.arg(),
            s.actor.arg(),
            s.value.arg(),
            s.prior.arg(),
            self.exclude.arg(),
            s.visits.arg(),
            b.params.arg(),
            b.reals.arg(),
            b.model.index.arg(),
            b.model.weights.arg(),
            b.model.values.arg(),
            b.scores.arg(),
        );
        Ok(())
    }
}
