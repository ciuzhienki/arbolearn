//! Optional tensor models for [`arbolearn::learning`] and [`arbolearn::rl`]. The core Rust types need no device.
//!
//! - [`supervised::Supervised`] fits regression, classification, or several objectives on one network.
//! - [`Dqn`] learns from replay with a value for each legal action.
//! - [`Ppo`] and [`CategoricalPpo`] learn bounded continuous or masked discrete actions from fresh trajectories.
//! - [`PolicyValue`] fits policy and value targets over fixed action slots.
//! - [`latent::Trainer`] learns an observation encoder, dynamics, and prediction heads from sequences.
//!
//! The default features are `cpu` and `search`. Use just `cpu` or `cuda` for learning without tree search. Add `search` for game encoders and the batched game evaluator. The shared root labels work with either configuration.
//!
//! Use `set_replicas(&[Device::cuda(1)])` on a learner created on CUDA device 0 for synchronous data parallel training. Use an empty slice to return to a single device. Each optimizer step splits the rows evenly across active devices and reduces gradients by sample count, in device order. The primary holds the optimizer and produces inference snapshots. Changing the devices preserves optimizer state and does not invalidate checkpoints.
//!
//! Each active shard needs a gradient path to at least one trainable parameter.
//! The gradient may be zero. Shards may use different subsets of parameters.
//!
//! Use a row-wise model with no mutable running statistics. Stochastic layers and floating-point reductions can give different results across device counts. For small batches the extra copying and synchronization can cost more than training on one device.
//!
//! Supply your own [`Network`] or start with a seeded [`Mlp`] or [`ResidualNet`]. Each learner can resume from a compatible [`Checkpoint`].
//!
//! ```
//! use arbolearn::rl::{Discrete, Step, Transition, control::EpsilonGreedy};
//! use arbolearn_burn::{Checkpoint, Dqn, Mlp, default_device};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let device = default_device();
//! let model = Mlp::new(2, 16, 3, &device, 11)?;
//! let mut learner = Dqn::new(model, &device, Default::default())?;
//! let row = Transition {
//!     observation: Discrete::new([1.0_f32, 0.0], [0, 2]),
//!     action: 2,
//!     info: (),
//!     next: Step::terminal(Discrete::new([0.0, 0.0], []), 1.0),
//! };
//! learner.update(&[&row])?;
//! let bytes = learner.checkpoint()?.to_bytes()?;
//! let mut another = Dqn::new(Mlp::new(2, 16, 3, &device, 55)?, &device, learner.config())?;
//! another.restore(&Checkpoint::from_bytes(bytes)?)?;
//! assert_eq!(another.updates(), 1);
//! let policy = another.policy(EpsilonGreedy::GREEDY);
//! assert_eq!(policy.values(&[&row.observation])?[0].len(), 2);
//! # Ok(())
//! # }
//! ```

use arbolearn::rl::control;
#[cfg(feature = "cuda")]
use llvm_sys as _;

pub use burn::tensor::Device;

/// Select the CPU for portable examples, or GPU zero when built with just `cuda`. Applications can pass their own Burn device to any learner.
#[cfg(any(feature = "cpu", feature = "cuda"))]
pub fn default_device() -> Device {
    #[cfg(feature = "cpu")]
    {
        Device::flex()
    }
    #[cfg(all(not(feature = "cpu"), feature = "cuda"))]
    {
        Device::cuda(0)
    }
}

mod _adam;
mod _backup;
#[cfg(feature = "cuda-graph")]
mod _capture;
#[cfg(all(feature = "cuda-graph", feature = "cube-loss", feature = "cube-adam"))]
pub use _capture::gradient::{CudaUpdate, PrepareCudaUpdate};
#[cfg(feature = "profile-rolling")]
pub use _capture::groups::sequence::window::CudaWindow;
#[cfg(feature = "cuda-graph")]
pub use _capture::{Captured, PrepareCudaGraph};
#[cfg(any(
    feature = "resident",
    feature = "cube-adam",
    feature = "cube-root",
    feature = "cube-loss",
    feature = "cube-linear",
    feature = "cuda-graph"
))]
mod _cube;
#[cfg(feature = "cuda-fast")]
mod _cuda_module;
#[cfg(feature = "cuda-fast")]
mod _graph;
mod _inference;
pub use _inference::ScorePolicy;
mod _loss;
#[cfg(feature = "cpu-fast")]
mod _matrix;
mod _network;
mod _parallel;
pub use _network::{Mlp, MlpWeights, Network};
mod _residual;
#[cfg(feature = "cpu-fast")]
pub use _residual::CpuResidual;
#[cfg(feature = "cuda-fast")]
pub use _residual::{
    CudaCheckpoint, CudaDistillation, CudaFitOptions, CudaFitPlan, CudaFitRun, CudaResidual,
};
#[cfg(all(feature = "cuda-fast", feature = "resident"))]
pub use _residual::{CudaPredictor, CudaResidualBatch, CudaResidualQueue};
pub use _residual::{PolicyLocality, ResidualConfig, ResidualNet, ValueSymmetry};
mod _checkpoint;
pub use _checkpoint::{Checkpoint, RecordError};
pub mod dqn;
pub mod latent;
#[cfg(any(
    feature = "profile-graph",
    feature = "cube-adam",
    feature = "cube-root",
    feature = "cube-loss",
    feature = "cube-linear"
))]
#[doc(hidden)]
pub mod profile {
    #[cfg(feature = "profile-graph")]
    pub use crate::_capture::Predictor;
    #[cfg(feature = "cube-blas")]
    pub use crate::_cube::blas::try_product;
    pub use crate::_cube::eager_cuda;
}
pub use dqn::{Dqn, DqnConfig};
pub mod planning;
pub use planning::PolicyValue;
pub mod ppo;
pub mod supervised;
pub use ppo::{CategoricalPpo, Ppo, PpoConfig};

/// Validation failures detected before an optimizer step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Dimensions,
    EmptyBatch,
    #[cfg(any(feature = "cuda-fast", feature = "resident"))]
    Cuda(&'static str),
    InvalidRate,
    InvalidGain,
    #[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
    InvalidDecay,
    InvalidUnits,
    InvalidInterval,
    Observation,
    Output,
    ActionSlot,
    DuplicateSlot,
    DuplicateParameter,
    Chance,
    PolicyTarget,
    ValueTarget,
    ValueWeight,
    SampleWeight,
    PpoConfig,
    StaleRollout,
    ActionMismatch,
    Discontinuous {
        lane: usize,
        row: usize,
    },
    Returns(arbolearn::rl::returns::Error),
    NonFiniteLoss,
    NoGradient,
    Control(control::Error),
}

/// Use the learner's error type in [`arbolearn::learning::evaluate_batches`].
impl From<arbolearn::root::Error> for Error {
    fn from(error: arbolearn::root::Error) -> Self {
        use arbolearn::root::Error;
        match error {
            Error::NoVisits => Self::EmptyBatch,
            Error::Dimensions => Self::Dimensions,
            Error::NonFinite => Self::NonFiniteLoss,
            Error::NoDecision | Error::InvalidRule => Self::Control(error.into()),
        }
    }
}

impl From<control::Error> for Error {
    fn from(error: control::Error) -> Self {
        Self::Control(error)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Dimensions => "expected positive representable model dimensions",
            Self::EmptyBatch => "expected a nonempty batch",
            Self::InvalidUnits => "expected positive finite reward and value units",
            #[cfg(any(feature = "cuda-fast", feature = "resident"))]
            Self::Cuda(operation) => return write!(f, "CUDA operation failed during {operation}"),
            Self::InvalidGain => "expected nonnegative finite gains and a symmetry blend in [0, 1]",
            Self::InvalidRate => "expected a finite positive single-precision learning rate",
            #[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
            Self::InvalidDecay => {
                "expected nonnegative finite policy decay with rate times decay at most one"
            }
            Self::InvalidInterval => "expected a positive update interval within the schedule",
            Self::Observation => "expected the configured number of finite features",
            Self::Output => "expected finite f32 model outputs with the configured width",
            Self::ActionSlot => "action index exceeds the network width",
            Self::Chance => "expected nonnegative finite chance weights with positive mass",
            Self::DuplicateParameter => {
                "register each floating-point parameter once and reuse it in forward"
            }
            Self::DuplicateSlot => "two actions map to the same network slot",
            Self::PolicyTarget => "expected a probability distribution over available actions",
            Self::ValueTarget => "expected a finite value target for every player",
            Self::ValueWeight => "expected a root value weight strictly between zero and one",
            Self::SampleWeight => {
                "expected one finite nonnegative weight per sample and at least one positive weight"
            }
            Self::PpoConfig => "invalid PPO parameters",
            Self::StaleRollout => "expected data sampled by the current policy",
            Self::ActionMismatch => "executed action or legal mask differs from the recorded draw",
            Self::Discontinuous { lane, row } => {
                return write!(
                    f,
                    "successor after row {row} does not match the next observation in lane {lane}"
                );
            }
            Self::Returns(error) => return std::fmt::Display::fmt(error, f),
            Self::NonFiniteLoss => "model parameters, loss, and squared gradients must be finite",
            Self::NoGradient => "expected a trainable model with a gradient path to the loss",
            Self::Control(error) => return std::fmt::Display::fmt(error, f),
        })
    }
}

impl std::error::Error for Error {}

#[cfg(all(
    test,
    feature = "cuda",
    any(feature = "cpu", feature = "cuda-graph", feature = "cube-linear")
))]
fn cuda_tests_enabled() -> bool {
    cuda_test_setting(|name| std::env::var_os(name))
}

#[cfg(test)]
fn cuda_test_setting(read: impl Fn(&str) -> Option<std::ffi::OsString>) -> bool {
    read("ARBOLEARN_TEST_CUDA")
        .or_else(|| read("MCTS_TEST_CUDA"))
        .as_deref()
        == Some(std::ffi::OsStr::new("1"))
}

#[test]
fn cuda_test_setting_prefers_the_new_variable_when_set() {
    for (current, legacy, enabled) in [
        (Some("1"), Some("0"), true),
        (Some("0"), Some("1"), false),
        (Some(""), Some("1"), false),
        (None, Some("1"), true),
        (None, Some("0"), false),
        (None, None, false),
    ] {
        assert_eq!(
            cuda_test_setting(|name| match name {
                "ARBOLEARN_TEST_CUDA" => current.map(Into::into),
                "MCTS_TEST_CUDA" => legacy.map(Into::into),
                _ => None,
            }),
            enabled,
            "current = {current:?}, legacy = {legacy:?}",
        );
    }
}
