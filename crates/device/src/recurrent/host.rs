//! Dense CPU inference on the same pending edges as a device round.

use super::{Recurrent, Request, StateScalar, TypedDynamics};

/// A fixed-width batch of independent expansions. Row `i` has state
/// range `i * width..(i+1) * width`. Use the same convention with
/// `players` for rewards and values, and `actions` for priors.
/// Padding rows have no request. Their replies are ignored.
///
/// The output buffers follow [`super::Dynamics`]. Write the child
/// player and discount for each live row. An omitted player or discount causes
/// [`crate::Error::Transition`] at the corresponding global row.
pub struct HostBatch<'a, S> {
    pub(crate) width: usize,
    pub(crate) players: usize,
    pub(crate) actions: usize,
    pub parents: &'a [S],
    pub children: &'a mut [S],
    pub rewards: &'a mut [f64],
    pub values: &'a mut [f64],
    pub priors: &'a mut [f64],
    pub next_players: &'a mut [u32],
    pub discounts: &'a mut [f64],
    pub(crate) group: crate::plan::Group<'a>,
    pub(crate) selected: &'a [u32],
    pub(crate) visits: &'a [u32],
    pub(crate) rollout_seed: u32,
}

impl<S: StateScalar> HostBatch<'_, S> {
    /// State scalars per row.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Reward and value coordinates per row.
    pub fn players(&self) -> usize {
        self.players
    }

    /// Prior entries per row.
    pub fn actions(&self) -> usize {
        self.actions
    }

    /// Number of local rows including padding.
    pub fn rows(&self) -> usize {
        self.selected.len()
    }

    /// Return the original action, global row and rollout key for an
    /// active row. Out-of-range rows and padding both return `None`.
    pub fn request(&self, row: usize) -> Option<Request> {
        let action = *self.selected.get(row)? as usize;
        let visit = *self.visits.get(row)?;
        (action < self.actions).then_some(Request {
            row: self.group.original(row),
            visit,
            action,
            rollout_seed: self.rollout_seed,
        })
    }

    /// Delegate a live row to the inline implementation. Useful for
    /// scalar tails or actions with few requests. Replaces any earlier
    /// reply in this row, including a partially written one. Ignores padding.
    #[allow(
        clippy::indexing_slicing,
        reason = "the checked request indexes each row-major buffer allocated by the driver"
    )]
    pub fn predict_row<M: TypedDynamics<S>>(&mut self, weights: &[S], row: usize) {
        let Some(request) = self.request(row) else {
            return;
        };
        let range = |size: usize| row * size..(row + 1) * size;
        let child = &mut self.children[range(self.width)];
        let reward = &mut self.rewards[range(self.players)];
        let value = &mut self.values[range(self.players)];
        let prior = &mut self.priors[range(self.actions)];
        child.fill(S::from_int(0));
        reward.fill(0.);
        value.fill(0.);
        prior.fill(-1.);
        let (actor, discount) = M::predict(
            request,
            weights,
            &self.parents[range(self.width)],
            child,
            reward,
            value,
            prior,
        );
        self.next_players[row] = u32::try_from(actor).unwrap_or(u32::MAX);
        self.discounts[row] = discount;
    }
}

/// Optional batched implementation of [`TypedDynamics`] for CPU
/// inference. It must return the same prediction for a request
/// regardless of the other rows, padding, worker count or block size.
/// A block calls this function only when at least one row needs a
/// new expansion. No policy or tree state is passed to the model.
///
/// Use [`crate::BatchedModel`] when states are opaque handles or an
/// external predictor must control batching across workers.
pub trait HostDynamics<S: StateScalar>: TypedDynamics<S> {
    fn predict_batch(parameters: &[S], batch: HostBatch<'_, S>);
}

#[derive(Clone, Copy)]
pub(crate) struct HostStep<S> {
    pub run: fn(&[S], HostBatch<'_, S>),
    pub minimum: usize,
}

impl<M: HostDynamics<S>, F, S: StateScalar> Recurrent<M, F, S> {
    /// Group CPU expansions into dense batches on each worker.
    /// CUDA scheduling is independent. Disable to compare against
    /// one inline [`TypedDynamics::predict`] call per new edge.
    #[must_use]
    pub fn with_host_batch(mut self, enabled: bool) -> Self {
        self.host_step = enabled.then_some(HostStep {
            run: M::predict_batch,
            minimum: 1,
        });
        self
    }
}
