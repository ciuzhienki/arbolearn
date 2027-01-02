//! A Rust framework combining machine learning and generalized Monte Carlo tree search to make decisions on CPUs and GPUs.
//!
//! Use the `learning` feature alone for supervised and unsupervised fits. The default build enables `rl` and `search`.
//!
//! - `learning` provides borrowed batches, feature scaling, linear models, clustering, and schedules.
//! - `rl` includes `learning` and adds environments, policies, replay, and evaluation.
//! - `search` provides rules, recurrent models, tree search, and inference drivers.
//! - Together they provide `rl::planning` for learning from search.
//!
//! Start with `learning::linear::Linear` for labeled rows, `learning::KMeans` for unlabeled rows, or `rl::Env` and `rl::Runner` for interaction. For search, implement the rules in `game` and start with `driver::Uniform`. The source examples include `regression`, `clustering`, `delivery`, and `take_away`.
//!
//! Each feature exposes `root` for action distributions and expected returns. A branch may be a fixed score, the first backup of an action, or an estimate from a deeper tree. The [`rng`] and [`utility`] modules are always available. See `docs/architecture.md` in the full repository for the design.
//!
//! Use [`utility::Backup`] for an edge, `root::BranchRule` for an ordered expansion or observed visits, and `root::Selection` to act on the result. A fixed score is already a depth-one return. Exact finite planning can share continuations across states. Learning extensions consume the resulting labels through `learning::Learner`.
//!
//! The alpha recommends the CPU paths above. Treat adaptive search, option learning, and resource scheduling as experimental. A passing simulation test alone does not show that more computation will improve a policy.

#[cfg(any(feature = "rl", feature = "search"))]
mod _slots;
#[cfg(feature = "search")]
#[cfg(test)]
mod _testing;
#[cfg(feature = "search")]
pub mod alloc;
#[cfg(feature = "search")]
pub mod driver;
#[cfg(feature = "search")]
pub mod game;
#[cfg(feature = "learning")]
pub mod learning;
#[cfg(feature = "rl")]
pub mod rl;
pub mod rng;
#[cfg(any(feature = "learning", feature = "search"))]
pub mod root;
#[cfg(feature = "search")]
pub mod sampled;
#[cfg(feature = "search")]
pub mod search;
#[cfg(feature = "search")]
pub use search::model;
pub mod utility;
