//! Keep a batched inference function outside the tree kernel. A state can be an opaque handle and need not implement `Clone`.

use super::Engine;
use super::{Config, Error, Outcome, Prediction, Root, Table, TransitionBatch};
use crate::{Columns, PackedTable, results::Output};
use std::{hash::Hash, num::NonZeroUsize};

/// A legal, previously unexpanded edge. The parent state is borrowed for the duration of a single model call.
/// For randomized estimates call [`Self::stream`] to key a simulation
/// by the original `row` and `visit`. Disable sharing across equal states if
/// different rows need independent simulations.
#[derive(Debug)]
pub struct Expansion<'a, S> {
    pub state: &'a S,
    pub action: usize,
    /// Index in the caller's search batch.
    pub row: usize,
    /// Zero-based visit within that row. Revisiting a known leaf does not require another prediction, so visits can skip numbers.
    pub visit: u32,
    /// [`Config::rollout_seed`] for a search. Zero in finite model discovery.
    pub rollout_seed: u32,
}

impl<S> Expansion<'_, S> {
    /// Initial state for a simulation at this expansion, as in a compiled model.
    pub fn stream(&self) -> u32 {
        crate::rollout::stream(self.rollout_seed, self.row, self.visit)
    }
}

/// One reply in the same order as the expansion requests. Reward and child values use fixed player coordinates.
#[derive(Clone, Debug)]
pub struct Transition<S> {
    pub child: Prediction<S>,
    pub reward: Vec<f64>,
    pub discount: f64,
}

/// A model failure leaves the initial predictions reusable. Side effects in the model itself are the caller's responsibility.
#[derive(Debug, PartialEq)]
pub enum CallbackError<E> {
    Search(Error),
    Model(E),
    Count { expected: usize, received: usize },
}

impl<E> From<Error> for CallbackError<E> {
    fn from(error: Error) -> Self {
        Self::Search(error)
    }
}
impl<E: std::fmt::Debug> std::fmt::Display for CallbackError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Search(error) => error.fmt(f),
            Self::Model(error) => write!(f, "prediction failed ({error:?})"),
            Self::Count { expected, received } => {
                write!(f, "expected {expected} predictions, received {received}")
            }
        }
    }
}
impl<E: std::fmt::Debug> std::error::Error for CallbackError<E> {}

/// Host trees with a single batched recurrent function. Use this for a model server, a neural network that needs a batch, or a simulator with arbitrary state. For a compiled per-row model see [`super::Recurrent`].
///
/// Each model call contains at most one new edge per active tree. The search reuses the child state on later visits, without padding or repeating an evaluation. Model outputs must be independent of batch order. The caller chooses the number of trees by the number of roots passed to a search.
///
/// ```
/// use arbolearn_device::{BatchedModel, Config, Prediction, Root, Transition};
/// let root=Prediction {state:String::from("start"),player:0,chance:false,value:vec![0.],priors:vec![Some(1.);2]};
/// let model=BatchedModel::new(vec![root])?;
/// let result=model.search(&[Root::new(0)], Config{budget:8,..Default::default()}, |batch,out|{
///     for p in batch {
///         assert_eq!(p.state,"start");
///         out.push(Transition {
///             child:Prediction{state:String::new(),player:0,chance:false,value:vec![0.],priors:vec![None;2]},
///             reward:vec![p.action as f64], discount:0.,
///         });
///     }
///     Ok::<_,()>(())
/// })?;
/// assert_eq!(result[0].action,Some(1));
/// # Ok::<(),Box<dyn std::error::Error>>(())
/// ```
pub struct BatchedModel<S, F = f64> {
    pub(crate) table: PackedTable<F>,
    pub(crate) states: Vec<S>,
    pub(super) leaf_keys: bool,
    workers: NonZeroUsize,
    batch_limit: Option<NonZeroUsize>,
}

impl<S> BatchedModel<S> {
    /// Compile the initial estimates once. As for [`Table`], all roots must have the same nonzero numbers of players and action slots.
    pub fn new(inputs: Vec<Prediction<S>>) -> Result<Self, Error> {
        let table = Table::predictions(&inputs)?;
        Ok(Self {
            table,
            workers: NonZeroUsize::MIN,
            batch_limit: None,
            leaf_keys: false,
            states: inputs.into_iter().map(|x| x.state).collect(),
        })
    }

    /// Use the single-precision search tree with the same states, callback
    /// and model inputs. See [`super::Recurrent::into_f32`]. No state is cloned.
    pub fn into_f32(self) -> Result<BatchedModel<S, f32>, Error> {
        Ok(BatchedModel {
            table: crate::table::Draft::new(self.table)?.finish()?,
            states: self.states,
            workers: self.workers,
            batch_limit: self.batch_limit,
            leaf_keys: self.leaf_keys,
        })
    }
}

impl<S> BatchedModel<S, f32> {
    /// As [`crate::F32Table::with_compensated_backups`].
    #[must_use]
    pub fn with_compensated_backups(mut self) -> Self {
        self.table = self.table.with_compensated_backups();
        self
    }
}

impl<S, F> BatchedModel<S, F> {
    /// Share tree work across up to this many CPU threads. State handles, key construction and the single prediction callback stay on the calling thread. Order, batch sizes, and seeds are unchanged. Defaults to one. Small batches may use fewer workers.
    #[must_use]
    pub fn with_workers(mut self, workers: NonZeroUsize) -> Self {
        self.workers = workers;
        self
    }

    /// The configured upper bound for the number of CPU tree workers.
    pub const fn workers(&self) -> NonZeroUsize {
        self.workers
    }

    /// Pass at most this many requests to one prediction call. Unlimited by default. Each round first gathers the requests of all workers and removes cached duplicates, then splits them in order. Results, rows, visits and seeds are unchanged.
    ///
    /// Each part starts with an empty [`TransitionBatch`] and must supply its own replies. An error in any part discards the entire search. [`Self::materialize`] uses the smaller of this bound and its own argument.
    #[must_use]
    pub fn with_batch_limit(mut self, limit: NonZeroUsize) -> Self {
        self.batch_limit = Some(limit);
        self
    }

    /// The configured upper bound for the number of requests per prediction call, or `None` if unlimited.
    pub const fn batch_limit(&self) -> Option<NonZeroUsize> {
        self.batch_limit
    }

    /// Enable chance outcomes below decision roots. Automatic if an initial state is a chance node.
    #[must_use]
    pub fn with_chance(mut self) -> Self {
        self.table.stochastic = true;
        self
    }

    /// Initial state handles in the order addressed by [`Root::state`].
    pub fn states(&self) -> &[S] {
        &self.states
    }
}

impl<S, F: Engine> BatchedModel<S, F> {
    /// Search a fresh batch. Append exactly one response per request to the empty [`TransitionBatch`] with `push` or `push_slices`. A transition into a terminal still supplies a value and reward. Set every child prior to `None` there.
    ///
    /// # Errors
    ///
    /// Checks root options and dimensions, reply count, player indices, fixed widths, finite rewards and estimates, nonnegative finite legal priors, chance support, and discounts. Forwards callback errors without retrying.
    pub fn search<E>(
        &self,
        roots: &[Root],
        config: Config,
        predict: impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<Vec<Outcome>, CallbackError<E>> {
        self.run::<(), _, _>(roots, config, None, predict)
    }

    /// As [`Self::search`], writing all results into contiguous columns.
    pub fn search_columns<E>(
        &self,
        roots: &[Root],
        config: Config,
        predict: impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<Columns, CallbackError<E>> {
        self.run::<(), _, _>(roots, config, None, predict)
    }

    /// As [`Self::search`], returning only the action of each root, with -1 for a missing decision. All transition and numerical checks still apply.
    pub fn search_actions<E>(
        &self,
        roots: &[Root],
        config: Config,
        predict: impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<Vec<i64>, CallbackError<E>> {
        self.run::<(), _, _>(roots, config, None, predict)
    }

    /// As [`Self::search_columns`], retaining a [`crate::Forest`] for further evaluation. No callback or state object is retained.
    pub fn search_forest<E>(
        &self,
        roots: &[Root],
        config: Config,
        predict: impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<crate::Forest, CallbackError<E>> {
        self.run::<(), _, _>(roots, config, None, predict)
    }

    /// Coalesce predictions for identical `(key(parent), action)` pairs within one search. This includes duplicates inside a batch, between trees and at different depths of a cycle. Each result has independent statistics for its full budget. Identical roots in a deterministic batch can share the calculation when returning final rows. Retaining a forest always builds separate trees.
    ///
    /// Use only for deterministic transitions. Equal keys must imply identical rewards, discounts and child predictions, independent of row, visit, or random draw. Include any history needed by the dynamics. Model random events as explicit chance slots. The cache holds one complete response per distinct edge and is dropped at the end of this call.
    ///
    /// The callback sees the first request for each missing edge in row order. It must supply exactly one reply per such request. All checks of [`Self::search`] still apply.
    pub fn search_cached<K: Eq + Hash, E>(
        &self,
        roots: &[Root],
        config: Config,
        key: impl Fn(&S) -> K,
        predict: impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<Vec<Outcome>, CallbackError<E>> {
        self.run(roots, config, Some(&key), predict)
    }

    /// As [`Self::search_cached`], writing the results into contiguous columns.
    pub fn search_columns_cached<K: Eq + Hash, E>(
        &self,
        roots: &[Root],
        config: Config,
        key: impl Fn(&S) -> K,
        predict: impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<Columns, CallbackError<E>> {
        self.run(roots, config, Some(&key), predict)
    }

    /// As [`Self::search_cached`], returning only the action of each root, with -1 for a missing decision. All transition and numerical checks still apply.
    pub fn search_actions_cached<K: Eq + Hash, E>(
        &self,
        roots: &[Root],
        config: Config,
        key: impl Fn(&S) -> K,
        predict: impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<Vec<i64>, CallbackError<E>> {
        self.run(roots, config, Some(&key), predict)
    }

    /// As [`Self::search_columns_cached`], retaining a [`crate::Forest`] for further evaluation. No callback or state object is retained.
    pub fn search_forest_cached<K: Eq + Hash, E>(
        &self,
        roots: &[Root],
        config: Config,
        key: impl Fn(&S) -> K,
        predict: impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<crate::Forest, CallbackError<E>> {
        self.run(roots, config, Some(&key), predict)
    }

    fn run<K: Eq + Hash, E, T: Output>(
        &self,
        roots: &[Root],
        config: Config,
        key: Option<&dyn Fn(&S) -> K>,
        mut predict: impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<T, CallbackError<E>> {
        F::callback(self, roots, config, key, &mut predict)
    }
}
