//! Enumerate deterministic edges once. The resulting model has no callback, Python object, or cached search statistics.

use super::{BatchedModel, CallbackError, Error, Expansion, Table, TransitionBatch, size};
use crate::{
    F32Table, PackedTable,
    table::{Draft, Snapshot},
};
use std::{collections::HashMap, hash::Hash, num::NonZeroUsize, sync::Arc};

/// Failure while turning a finite callback into a [`Table`].
#[derive(Debug, PartialEq)]
pub enum MaterializeError<E> {
    /// The callback or one of its replies failed validation.
    Expansion(CallbackError<E>),
    /// The next distinct state would exceed the configured bound.
    Limit { max_states: usize },
    /// Another occurrence of this key has different predictions.
    Conflict { state: usize },
}

impl<E> From<CallbackError<E>> for MaterializeError<E> {
    fn from(error: CallbackError<E>) -> Self {
        Self::Expansion(error)
    }
}

impl<E> From<Error> for MaterializeError<E> {
    fn from(error: Error) -> Self {
        CallbackError::from(error).into()
    }
}

impl<E: std::fmt::Debug> std::fmt::Display for MaterializeError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Expansion(e) => e.fmt(f),
            Self::Limit { max_states } => {
                write!(f, "model exceeds the limit of {max_states} states")
            }
            Self::Conflict { state } => {
                write!(f, "inconsistent predictions for the key of state {state}")
            }
        }
    }
}
impl<E: std::fmt::Debug> std::error::Error for MaterializeError<E> {}

#[derive(PartialEq, Eq, Hash)]
enum Key<K> {
    Live(K),
    Leaf(K),
    Terminal(u32, u32, Vec<u64>),
}

enum Handle<'a, S> {
    Root(&'a S),
    Child(S),
    Alias(usize),
    Closed,
}

impl<S> Handle<'_, S> {
    fn get(&self) -> Option<&S> {
        match self {
            Self::Root(state) => Some(state),
            Self::Child(state) => Some(state),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct Row<'a> {
    header: [u32; 2],
    values: &'a [f64],
    slots: &'a [f64],
}

impl Row<'_> {
    fn priors(&self) -> impl Iterator<Item = f64> {
        self.slots.iter().copied()
    }

    // Reward and child fields may already contain resolved edges. Compare only the prediction.
    fn same(&self, other: Row<'_>) -> bool {
        self.header == other.header && self.values == other.values && self.slots == other.slots
    }

    fn key<K>(&self, leaf_keys: bool, id: impl FnOnce() -> K) -> Key<K> {
        if self.priors().any(|x| x >= 0.) {
            Key::Live(id())
        } else if leaf_keys {
            Key::Leaf(id())
        } else {
            let [player, chance] = self.header;
            Key::Terminal(
                player,
                chance,
                self.values.iter().map(|v| v.to_bits()).collect(),
            )
        }
    }
}

impl<F: Snapshot> Draft<F> {
    // The packed layout is always complete, including placeholder indices on newly discovered rows.
    fn prediction_row(&self, state: usize) -> Result<Row<'_>, Error> {
        let n = 2 + self.actions;
        let m = self.actions;
        let header = self
            .index
            .get(state * n..state * n + 2)
            .and_then(|s| s.try_into().ok())
            .ok_or(Error::Dimensions)?;
        let p = self.players;
        let values = self
            .values
            .get(state * p..state * p + p)
            .ok_or(Error::Dimensions)?;
        let slots = self
            .weights
            .get(state * m..state * m + m)
            .ok_or(Error::Dimensions)?;
        Ok(Row {
            header,
            values,
            slots,
        })
    }

    fn add_row(&mut self, row: Row<'_>) -> Result<usize, Error> {
        let state = self.states;
        let n = 2 + self.actions;
        let m = self.actions * (1 + self.players);
        let end = size(state + 1, n)?;
        let end_data = size(state + 1, m)?;
        let index = Arc::make_mut(&mut self.index);
        let weights = Arc::make_mut(&mut self.weights);
        weights
            .try_reserve(self.actions)
            .map_err(|_| Error::Dimensions)?;
        let data = Arc::make_mut(&mut self.data);
        index.try_reserve(n).map_err(|_| Error::Dimensions)?;
        data.try_reserve(m).map_err(|_| Error::Dimensions)?;
        let values = Arc::make_mut(&mut self.values);
        values
            .try_reserve(self.players)
            .map_err(|_| Error::Dimensions)?;
        index.extend_from_slice(&row.header);
        index.resize(end, 0);
        values.extend_from_slice(row.values);
        weights.extend_from_slice(row.slots);
        data.resize(end_data, F::default());
        self.states += 1;
        Ok(state)
    }

    fn connect(
        &mut self,
        state: usize,
        action: usize,
        child: usize,
        reward: &[f64],
        discount: f64,
    ) -> Result<(), Error> {
        let n = 2 + self.actions;
        let edge = 1 + self.players;
        let m = self.actions * edge;
        let start = state * m + action * edge;
        *Arc::make_mut(&mut self.index)
            .get_mut(state * n + 2 + action)
            .ok_or(Error::Dimensions)? = child as u32;
        let [d, r @ ..] = Arc::make_mut(&mut self.data)
            .get_mut(start..start + edge)
            .ok_or(Error::Dimensions)?
        else {
            return Err(Error::Dimensions);
        };
        *d = F::value(discount).ok_or(Error::Model { state })?;
        for (dst, &src) in r.iter_mut().zip(reward) {
            *dst = F::value(src).ok_or(Error::Model { state })?;
        }
        Ok(())
    }

    fn copy_row(&mut self, from: usize, to: usize) {
        let n = 2 + self.actions;
        let m = self.actions * (1 + self.players);
        let p = self.players;
        let a = self.actions;
        Arc::make_mut(&mut self.weights).copy_within(from * a..(from + 1) * a, to * a);
        Arc::make_mut(&mut self.values).copy_within(from * p..(from + 1) * p, to * p);
        Arc::make_mut(&mut self.index).copy_within(from * n..(from + 1) * n, to * n);
        Arc::make_mut(&mut self.data).copy_within(from * m..(from + 1) * m, to * m);
    }
}

struct Builder<'a, S, K, F> {
    table: Draft<F>,
    handles: Vec<Handle<'a, S>>,
    known: HashMap<Key<K>, usize>,
    leaf_keys: bool,
    max_states: usize,
    cursor: usize,
}

impl<'a, S, K: Hash + Eq, F: Snapshot> Builder<'a, S, K, F> {
    fn start<E>(
        model: &'a BatchedModel<S>,
        key: &impl Fn(&S) -> K,
        max_states: usize,
    ) -> Result<Self, MaterializeError<E>> {
        if model.table.states > max_states {
            return Err(MaterializeError::Limit { max_states });
        }
        let table = Draft::new(model.table.clone())?;
        let mut handles = Vec::with_capacity(table.states);
        let mut known = HashMap::new();
        for (i, state) in model.states.iter().enumerate() {
            let row = table.prediction_row(i)?;
            let id = row.key(model.leaf_keys, || key(state));
            let handle = if let Some(&first) = known.get(&id) {
                if !row.same(table.prediction_row(first)?) {
                    return Err(MaterializeError::Conflict { state: first });
                }
                Handle::Alias(first)
            } else {
                let live = matches!(id, Key::Live(_));
                known.insert(id, i);
                if live {
                    Handle::Root(state)
                } else {
                    Handle::Closed
                }
            };
            handles.push(handle);
        }
        Ok(Self {
            table,
            handles,
            known,
            leaf_keys: model.leaf_keys,
            max_states,
            cursor: 0,
        })
    }

    fn discover<E>(
        &mut self,
        child: S,
        row: Row<'_>,
        key: &impl Fn(&S) -> K,
    ) -> Result<usize, MaterializeError<E>> {
        let id = row.key(self.leaf_keys, || key(&child));
        if let Some(&first) = self.known.get(&id) {
            if !row.same(self.table.prediction_row(first)?) {
                return Err(MaterializeError::Conflict { state: first });
            }
            return Ok(first);
        }
        if self.table.states >= self.max_states {
            return Err(MaterializeError::Limit {
                max_states: self.max_states,
            });
        }
        let index = self.table.add_row(row)?;
        self.handles.push(if matches!(id, Key::Live(_)) {
            Handle::Child(child)
        } else {
            Handle::Closed
        });
        self.known.insert(id, index);
        Ok(index)
    }

    fn pending(&mut self, limit: usize, batch: &mut Vec<(usize, usize)>) -> Result<(), Error> {
        batch.clear();
        let a = self.table.actions;
        while self.cursor / a < self.table.states && batch.len() < limit {
            let state = self.cursor / a;
            let offset = self.cursor % a;
            if self.handles.get(state).and_then(Handle::get).is_some() {
                for (action, p) in self
                    .table
                    .prediction_row(state)?
                    .priors()
                    .enumerate()
                    .skip(offset)
                {
                    self.cursor += 1;
                    if p >= 0. {
                        batch.push((state, action));
                        if batch.len() == limit {
                            break;
                        }
                    }
                }
            } else {
                self.cursor += a - offset;
            }
        }
        Ok(())
    }

    // A split batch may still need its last parent. Only release rows the cursor has completely passed. Keep keys and table indices for later back edges.
    fn retire(&mut self, start: usize) -> Result<(), Error> {
        let end = self.cursor / self.table.actions;
        for handle in self.handles.get_mut(start..end).ok_or(Error::Dimensions)? {
            if matches!(handle, Handle::Child(_)) {
                *handle = Handle::Closed;
            }
        }
        Ok(())
    }

    fn resolve<E>(
        &mut self,
        batch: &[(usize, usize)],
        replies: &mut TransitionBatch<S>,
        key: &impl Fn(&S) -> K,
    ) -> Result<(), MaterializeError<E>> {
        let players = self.table.players;
        let data = &mut replies.data;
        let actions = self.table.actions;
        crate::table::normalize_replies(data, players, actions).map_err(|e| match e {
            Error::Model { state } => batch
                .get(state)
                .map_or(Error::Dimensions, |&(row, _)| Error::Transition { row }),
            e => e,
        })?;
        let predictions = data
            .value
            .chunks_exact(players)
            .zip(data.prior.chunks_exact(actions));
        let responses = data
            .records
            .iter()
            .zip(data.reward.chunks_exact(players))
            .zip(predictions)
            .zip(replies.states.drain(..));
        for (&(row, action), (((meta, reward), (values, slots)), state)) in
            batch.iter().zip(responses)
        {
            if (meta.chance && !self.table.stochastic)
                || !(0.0..=1.0).contains(&meta.discount)
                || !reward.iter().all(|v| v.is_finite())
            {
                return Err(Error::Transition { row }.into());
            }
            let prediction = Row {
                header: [meta.player as u32, u32::from(meta.chance)],
                values,
                slots,
            };
            let child = self.discover(state, prediction, key)?;
            self.table
                .connect(row, action, child, reward, meta.discount)?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<PackedTable<F>, Error> {
        for (id, handle) in self.handles.into_iter().enumerate() {
            if let Handle::Alias(first) = handle {
                self.table.copy_row(first, id);
            }
        }
        // Enabling chance predictions while exploring does not imply a stochastic edge was found.
        self.table.stochastic = self
            .table
            .index
            .chunks_exact(2 + self.table.actions)
            .any(|row| row.get(1) == Some(&1));
        // Release the key map before allocating any narrow prediction plane.
        drop(self.known);
        self.table.finish()
    }
}

impl<S> BatchedModel<S> {
    /// Keep distinct keys for leaves when building a table with [`Self::materialize`] or [`Self::materialize_f32`]. Use this before [`Table::with_values`] when two time limits can have equal estimates now and different estimates later.
    ///
    /// The key function must accept **every** state, including initial leaves and zero-discount terminals. Leaves sharing a key must agree on the player, chance flag and values. A leaf and an expandable state can use the same key. Only the expandable state receives prediction requests. Online searches keep their usual caching rules.
    #[must_use]
    pub fn with_leaf_keys(mut self) -> Self {
        self.leaf_keys = true;
        self
    }

    /// Enumerate all reachable edges of a finite model in batches. Search the resulting table on CPU or CUDA without further model calls. Initial state indices stay unchanged, even for duplicate inputs. Additional states follow in discovery order.
    ///
    /// As for [`Self::search_cached`], equal live keys must have identical dynamics, independent of row, visit, and batch order. They must also agree on player, chance, values, and normalized priors. By default leaves use only their prediction and never call `key`. [`Self::with_leaf_keys`] also keys leaves by state. Include time or history in each key when it affects these quantities. Represent stochastic transitions with explicit chance slots.
    ///
    /// The callback sees each legal slot of each distinct live key once, including zero priors. [`Expansion::row`] is the parent table index and [`Expansion::visit`] is zero. At most `batch_limit` edges appear in one call, or fewer if [`Self::with_batch_limit`] sets a smaller bound. The state bound includes all initial positions and distinct leaves. The builder drops child states once it has processed all their slots. It retains the keys for the duration of the traversal.
    ///
    /// # Errors
    ///
    /// Returns [`MaterializeError::Limit`] when a new row would exceed `max_states`, [`MaterializeError::Conflict`] for inconsistent predictions, or the underlying callback or validation error. A failure discards the entire partial table.
    ///
    /// ```
    /// use arbolearn_device::{BatchedModel, Prediction, Transition};
    /// use std::num::NonZeroUsize;
    /// let node = |n: u32| Prediction {
    ///     state:n, player:0, chance:false, value:vec![0.],
    ///     priors:vec![(n > 0).then_some(1.)],
    /// };
    /// let model = BatchedModel::new(vec![node(3)])?;
    /// let table = model.materialize(4, NonZeroUsize::MIN, |n| *n, |batch, out| {
    ///     for q in batch {
    ///         out.push(Transition { child:node(q.state - 1),reward:vec![1.],discount:1. });
    ///     }
    ///     Ok::<_, ()>(())
    /// })?;
    /// assert_eq!(table.states(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn materialize<K: Eq + Hash, E>(
        &self,
        max_states: usize,
        batch_limit: NonZeroUsize,
        key: impl Fn(&S) -> K,
        predict: impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<Table, MaterializeError<E>> {
        self.materialize_as(max_states, batch_limit, key, predict)
    }

    /// Enumerate as in [`Self::materialize`] and store each discovered edge
    /// directly in single precision. Equal keys must agree on predictions in
    /// double precision, even if rounding would hide a disagreement. The
    /// completed graph uses the same conversions as [`Table::to_f32`].
    ///
    /// # Errors
    ///
    /// In addition to enumeration errors, rejects numeric overflow and any
    /// positive normalized prior that rounds to zero. Edge overflow can stop
    /// traversal early. No partial table escapes.
    pub fn materialize_f32<K: Eq + Hash, E>(
        &self,
        max_states: usize,
        batch_limit: NonZeroUsize,
        key: impl Fn(&S) -> K,
        predict: impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<F32Table, MaterializeError<E>> {
        self.materialize_as(max_states, batch_limit, key, predict)
    }

    pub(crate) fn materialize_as<F: Snapshot, K: Eq + Hash, E>(
        &self,
        max_states: usize,
        batch_limit: NonZeroUsize,
        key: impl Fn(&S) -> K,
        mut predict: impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<PackedTable<F>, MaterializeError<E>> {
        let limit = self
            .batch_limit()
            .map_or(batch_limit, |bound| bound.min(batch_limit));
        let mut builder = Builder::start(self, &key, max_states)?;
        let mut batch = Vec::new();
        let mut replies = TransitionBatch::new(self.table.players, self.table.actions);
        loop {
            let start = builder.cursor / self.table.actions;
            builder.pending(limit.get(), &mut batch)?;
            if batch.is_empty() {
                return Ok(builder.finish()?);
            }
            let mut requests = Vec::with_capacity(batch.len());
            for &(row, action) in &batch {
                let state = builder
                    .handles
                    .get(row)
                    .and_then(Handle::get)
                    .ok_or(Error::Dimensions)?;
                requests.push(Expansion {
                    state,
                    action,
                    row,
                    visit: 0,
                    rollout_seed: 0,
                });
            }
            replies.clear();
            predict(&requests, &mut replies).map_err(CallbackError::Model)?;
            replies.verify(self.table.players, self.table.actions, &requests)?;
            builder.retire(start)?;
            builder.resolve(&batch, &mut replies, &key)?;
        }
    }
}
