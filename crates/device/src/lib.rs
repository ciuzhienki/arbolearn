//! Batched model search in Rust. The same search functions run on the host and inside
//! CubeCL kernels. The default build needs no GPU toolkit or tensor library.
//!
//! A [`Table`] describes a finite model. Each batch row has an independent tree, visit budget, and optional exclusions. Values use the same player order everywhere.

#[cfg(feature = "cuda")]
use llvm_sys as _;
#[cfg(feature = "cuda")]
pub mod cuda;
mod kernel;
pub mod nn;
pub mod recurrent;
pub mod rollout;
pub use recurrent::{
    BatchedModel, CallbackError, Dynamics, Expansion, HostBatch, HostDynamics, MaterializeError,
    Prediction, Recurrent, Request, StateScalar, Transition, TransitionBatch, TypedDynamics,
};
mod forest;
mod mdp;
mod plan;
mod results;
pub use forest::{Forest, RevaluedRoot, VectorTargets};
mod returns;
mod targets;
mod workers;
pub use results::Columns;
pub use returns::{
    ActionSteps, DecisionBatch, DecisionSteps, SharedColumn, TraceBatch, TraceColumns, TraceSteps,
    VTraceColumns, VTraceSteps,
};
pub use targets::{RootBlock, RootReadout, RootScores, RootStream, TargetColumns, VisitRow};
pub use workers::cpu_worker_limit;
#[cfg(feature = "pool")]
pub use workers::release_workers;
mod planner;
pub use planner::{ForestPlanner, LatentPlanner, ModelError, ModelPlanner, Planner, TreePrecision};
mod table;
pub use arbolearn::rl::control::Boltzmann;
pub use arbolearn::search::{RootPolicy, Transform};
pub use table::{
    Edge, F32Table, PackedTable, State, Table, TableColumns, TableEvaluator, TableGame,
};

/// Choice of action within a decision node. Nature always follows its own probabilities.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Rule {
    #[default]
    Tracking,
    /// With [`RootPolicy::Interior`], complete missing Q and form the
    /// improved policy with equal weights on all available actions.
    /// Ties on visits still favor the model prior.
    Uct {
        c: f64,
    },
    Puct {
        c: f64,
        fpu: f64,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Hard upper bound for each row.
    pub budget: u32,
    /// Spend visits on a decision root with one available action to improve its value target.
    /// The default returns its original estimate, as in [`arbolearn::search::Config::search_single_action`].
    pub search_single_action: bool,
    /// Maximum transitions from a root. A horizon leaf retains its predicted value.
    pub max_depth: Option<u32>,
    /// Weight on the return beyond each new decision. One keeps ordinary backups. See [`arbolearn::rl::planning::LambdaModel`] for the equivalent host evaluator.
    pub trace_decay: f64,
    pub rule: Rule,
    /// `None` selects the adaptive width of [`arbolearn::search::Spec::adaptive`].
    pub root: Option<RootPolicy>,
    pub transform: Transform,
    /// Cap the visit factor in final standardized recommendations and policy targets, as in [`arbolearn::search::Config::root_scale_limit`]. Allocation, reported counts and Q are unchanged.
    pub root_scale_limit: Option<std::num::NonZeroU32>,
    /// Leave tied actions eligible during the first round after a reduction in width, as in Mctx. By default sequential halving fixes the survivors before that round. Requires halving.
    pub reconsider: bool,
    /// One fixed random draw per root slot. Zero gives deterministic play.
    pub gumbel_scale: f64,
    /// Draws the Gumbel noise at decision roots.
    pub seed: u64,
    /// Key for simulations in [`Request`] and [`Expansion`]. Models
    /// can use [`rollout::stream()`] without changing their parameters.
    /// Independent of root noise. Ignored in a finite table.
    pub rollout_seed: u32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            budget: 64,
            search_single_action: false,
            max_depth: None,
            trace_decay: 1.,
            rule: Rule::Tracking,
            root: Some(RootPolicy::HALVING),
            transform: Transform::default(),
            root_scale_limit: None,
            reconsider: false,
            gumbel_scale: 0.0,
            seed: 0,
            rollout_seed: 0,
        }
    }
}

/// Exclusions never change the support below the root.
#[derive(Clone, Debug)]
pub struct Root {
    pub state: usize,
    /// Clipped to [`Config::budget`]. Defaults to the full budget.
    pub budget: Option<u32>,
    /// Override the batch stream with an independent Gumbel seed for this root.
    pub seed: Option<u64>,
    pub exclude: Vec<usize>,
}

impl Root {
    pub fn new(state: usize) -> Self {
        Self {
            state,
            budget: None,
            seed: None,
            exclude: Vec::new(),
        }
    }
}

/// Completed search results. Slots are in the original action order.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    /// No action at a terminal, masked-out or chance root.
    pub action: Option<usize>,
    pub visits: Vec<u32>,
    pub value: Vec<f64>,
    pub improved: Vec<f64>,
    pub policy_value: Vec<f64>,
    /// Completed action values, indexed by action then player. Excluded and illegal slots are zero.
    pub qvalues: Vec<Vec<f64>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Dimensions,
    Model { state: usize },
    Root { row: usize },
    Config,
    Numerical { row: usize },
    Transition { row: usize },
    Device(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dimensions => {
                f.write_str("expected nonempty, addressable model and batch dimensions")
            }
            Self::Model { state } => write!(f, "inconsistent or nonfinite model at state {state}"),
            Self::Root { row } => write!(f, "invalid state or exclusion at root {row}"),
            Self::Config => f.write_str("invalid search or return parameters"),
            Self::Numerical { row } => write!(f, "nonfinite return in row {row}"),
            Self::Transition { row } => write!(f, "invalid transition in row {row}"),
            Self::Device(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {}
