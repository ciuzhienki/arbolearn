//! Write scalar or vectorized model predictions into the same reusable kernel inputs.

use super::{CallbackError, Error, Expansion, Transition};

// Only these columns are read by tree workers. State objects can be thread-local.
pub(crate) struct Metadata {
    pub handle: u32,
    pub player: usize,
    pub chance: bool,
    pub discount: f64,
}

#[derive(Default)]
pub(crate) struct Replies {
    pub records: Vec<Metadata>,
    pub reward: Vec<f64>,
    pub value: Vec<f64>,
    pub prior: Vec<f64>,
}

/// The driver's reusable output buffer for [`super::BatchedModel`]. Append in request order. The search validates the entire batch, including the lengths of individual rows, before exposing results.
pub struct TransitionBatch<S> {
    pub(crate) states: Vec<S>,
    pub(crate) data: Replies,
    bad_width: Option<usize>,
    players: usize,
    actions: usize,
}

impl<S> TransitionBatch<S> {
    pub(crate) fn new(players: usize, actions: usize) -> Self {
        Self {
            states: Vec::new(),
            data: Replies::default(),
            bad_width: None,
            players,
            actions,
        }
    }

    pub fn len(&self) -> usize {
        self.states.len()
    }

    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Append one owned response.
    pub fn push(&mut self, reply: Transition<S>) {
        let child = reply.child;
        self.push_slices(
            child.state,
            child.player,
            child.chance,
            &child.value,
            child.priors,
            &reply.reward,
            reply.discount,
        );
    }

    /// Append borrowed slices from a batch without allocating vectors for each response. Use `None` for unavailable slots. Copies all numeric data and takes ownership of just the new state.
    #[allow(clippy::too_many_arguments)]
    pub fn push_slices(
        &mut self,
        state: S,
        player: usize,
        chance: bool,
        value: &[f64],
        priors: impl IntoIterator<Item = Option<f64>>,
        reward: &[f64],
        discount: f64,
    ) {
        let data = &mut self.data;
        let start = data.prior.len();
        data.prior.extend(priors.into_iter().map(|slot| match slot {
            None => -1.,
            Some(x) if x >= 0. => x,
            // A negative number on a legal slot must never become kernel padding.
            Some(_) => f64::NAN,
        }));
        if value.len() != self.players
            || reward.len() != self.players
            || data.prior.len() - start != self.actions
            || self.states.len().checked_mul(self.actions) != Some(start)
        {
            self.bad_width.get_or_insert(self.states.len());
        }
        self.states.push(state);
        data.records.push(Metadata {
            handle: 0,
            player,
            chance,
            discount,
        });
        data.reward.extend_from_slice(reward);
        data.value.extend_from_slice(value);
    }

    pub(crate) fn verify<E>(
        &self,
        players: usize,
        actions: usize,
        requests: &[Expansion<'_, S>],
    ) -> Result<(), CallbackError<E>> {
        // A callback can swap two output buffers during a nested search.
        if self.players != players || self.actions != actions {
            return Err(Error::Dimensions.into());
        }
        if requests.len() != self.len() {
            return Err(CallbackError::Count {
                expected: requests.len(),
                received: self.len(),
            });
        }
        if let Some(slot) = self.bad_width {
            let row = requests.get(slot).ok_or(Error::Dimensions)?.row;
            return Err(Error::Transition { row }.into());
        }
        // The callback may catch an unwind from a partially consumed prior iterator. Never append that tail to the next cache row.
        if self.len().checked_mul(actions) != Some(self.data.prior.len()) {
            return Err(Error::Dimensions.into());
        }
        Ok(())
    }

    pub(crate) fn append(&mut self, other: &mut Self) -> Result<(), Error> {
        for (i, row) in other.data.records.iter_mut().enumerate() {
            row.handle = u32::try_from(self.len() + i).map_err(|_| Error::Dimensions)?;
        }
        self.absorb(other);
        Ok(())
    }

    /// Move verified replies to the end of this buffer without assigning handles.
    pub(crate) fn absorb(&mut self, other: &mut Self) {
        self.states.append(&mut other.states);
        self.data.records.append(&mut other.data.records);
        self.data.reward.append(&mut other.data.reward);
        self.data.value.append(&mut other.data.value);
        self.data.prior.append(&mut other.data.prior);
    }

    /// Keep only handles that a later expansion could need.
    pub(crate) fn save(
        &mut self,
        stored: &mut Vec<S>,
        mut keep: impl Iterator<Item = bool>,
    ) -> Result<(), Error> {
        let slots = self.data.prior.chunks_exact(self.actions);
        for ((row, state), priors) in self
            .data
            .records
            .iter_mut()
            .zip(self.states.drain(..))
            .zip(slots)
        {
            if keep.next().ok_or(Error::Dimensions)? && priors.iter().any(|&x| x >= 0.) {
                row.handle = u32::try_from(stored.len()).map_err(|_| Error::Dimensions)?;
                stored.push(state);
            }
        }
        debug_assert!(keep.next().is_none());
        Ok(())
    }

    pub(crate) fn clear(&mut self) {
        self.states.clear();
        self.bad_width = None;
        self.data.records.clear();
        self.data.reward.clear();
        self.data.value.clear();
        self.data.prior.clear();
    }
}

impl<S> Extend<Transition<S>> for TransitionBatch<S> {
    fn extend<T: IntoIterator<Item = Transition<S>>>(&mut self, iter: T) {
        for response in iter {
            self.push(response);
        }
    }
}
