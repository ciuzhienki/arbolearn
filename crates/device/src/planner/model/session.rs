//! Keep model-owned handles alive independently of the tree's compact state IDs.

use super::*;
use arbolearn::model::{Input, Prediction, Transition};

type Row<H, U> = Prediction<H, usize, U>;

pub(super) struct Session<'a, S, M: Model<S, usize>> {
    model: &'a mut M,
    roots: Vec<Row<M::Handle, M::Utility>>,
    replies: Vec<Transition<M::Handle, usize, M::Utility>>,
    handles: Vec<M::Handle>,
    inputs: Vec<Input<M::Handle, usize>>,
    slots: Vec<Option<f64>>,
    reward: Vec<f64>,
    value: Vec<f64>,
}

fn take<H, U: Utility>(prediction: &mut Row<H, U>) -> Option<H> {
    match std::mem::replace(prediction, Prediction::Terminal(U::zero())) {
        Prediction::Decision { handle, .. } | Prediction::Chance { handle, .. } => Some(handle),
        Prediction::Terminal(_) => None,
    }
}

// Retire even surplus predictions and anything the evaluator appended before unwinding.
impl<S, M: Model<S, usize>> Drop for Session<'_, S, M> {
    fn drop(&mut self) {
        self.inputs.clear();
        for handle in self
            .handles
            .drain(..)
            .chain(self.roots.iter_mut().filter_map(take))
            .chain(self.replies.iter_mut().filter_map(|r| take(&mut r.child)))
        {
            self.model.release(handle);
        }
    }
}

fn fill<U: Utility>(values: &mut Vec<f64>, utility: U) {
    values.clear();
    values.extend((0..U::PLAYERS).map(|p| utility.of(p)));
}

// The caller has validated the prediction, including uniqueness and finite weights.
fn encode<H, U: Utility>(
    prediction: &mut Row<H, U>,
    slots: &mut [Option<f64>],
    handles: &mut Vec<H>,
) -> Result<(usize, usize, bool), PlanError> {
    slots.fill(None);
    let mut insert = |a: usize, weight| {
        *slots
            .get_mut(a)
            .ok_or(PlanError::Search(arbolearn::search::Error::InvalidActions))? = Some(weight);
        Ok::<_, PlanError>(())
    };
    let (player, chance) = match prediction {
        Prediction::Decision {
            player,
            actions,
            priors,
            ..
        } => {
            for (&a, &weight) in actions.iter().zip(priors.iter()) {
                insert(a, f64::from(weight.max(0.)))?;
            }
            (usize::from(*player), false)
        }
        Prediction::Chance { outcomes, .. } => {
            for &(a, weight) in outcomes.iter() {
                insert(a, weight)?;
            }
            (0, true)
        }
        // No state is attached to a terminal. Use a permanent invalid index so even an unexpected request cannot borrow a later child's handle.
        Prediction::Terminal(_) => return Ok((usize::MAX, 0, false)),
    };
    let index = handles.len();
    if let Some(handle) = take(prediction) {
        handles.push(handle);
    }
    Ok((index, player, chance))
}

impl<'a, S, M: Model<S, usize>> Session<'a, S, M> {
    pub(super) fn new(model: &'a mut M, width: usize) -> Self {
        Self {
            model,
            roots: Vec::new(),
            replies: Vec::new(),
            handles: Vec::new(),
            inputs: Vec::new(),
            slots: vec![None; width],
            reward: Vec::new(),
            value: Vec::new(),
        }
    }

    pub(super) fn initial(
        &mut self,
        observations: &[&Discrete<S, usize>],
    ) -> Result<BatchedModel<usize>, ModelError> {
        self.model.initial(observations, &mut self.roots);
        if self.roots.len() != observations.len() {
            return Err(CallbackError::Model(self.model.incomplete_batch()));
        }
        let mut batch = Vec::with_capacity(self.roots.len());
        for (row, root) in self.roots.iter_mut().enumerate() {
            if !matches!(root, Prediction::Decision { .. }) {
                return Err(Error::Root { row }.into());
            }
            root.check_ordered()
                .map_err(|e| CallbackError::Model(PlanError::Search(e)))?;
            let value = root.value();
            let (state, player, chance) =
                encode(root, &mut self.slots, &mut self.handles).map_err(CallbackError::Model)?;
            batch.push(crate::Prediction {
                state,
                player,
                chance,
                value: (0..M::Utility::PLAYERS).map(|p| value.of(p)).collect(),
                priors: self.slots.clone(),
            });
        }
        BatchedModel::new(batch).map_err(ModelError::from)
    }

    pub(super) fn materialize<F: Snapshot, K: Eq + std::hash::Hash>(
        self,
        driver: &BatchedModel<usize>,
        max_states: usize,
        batch_limit: NonZeroUsize,
        key: impl Fn(&M::Handle) -> K,
    ) -> Result<PackedTable<F>, MaterializeError<PlanError>> {
        // Both callbacks run sequentially on the caller. Never keep a handle borrow across a model call, which can grow the arena. Only encode creates the live indices passed to key.
        let session = std::cell::RefCell::new(self);
        driver.materialize_as(
            max_states,
            batch_limit,
            |id| session.borrow().handles.get(*id).map(&key),
            |batch, out| session.borrow_mut().expand(batch, out),
        )
    }

    pub(super) fn expand(
        &mut self,
        requests: &[Expansion<'_, usize>],
        out: &mut TransitionBatch<usize>,
    ) -> Result<(), PlanError> {
        self.inputs.clear();
        for request in requests {
            let handle = self.handles.get(*request.state).ok_or(PlanError::Model)?;
            self.inputs.push(Input {
                parent: handle.clone(),
                action: request.action,
            });
        }
        let refs: Vec<_> = self.inputs.iter().collect();
        self.model.evaluate(&refs, &mut self.replies);
        if self.replies.len() != requests.len() {
            return Err(self.model.incomplete_batch());
        }
        for response in &mut self.replies {
            response.check_ordered().map_err(PlanError::Search)?;
            fill(&mut self.reward, response.reward);
            fill(&mut self.value, response.child.value());
            let (state, player, chance) =
                encode(&mut response.child, &mut self.slots, &mut self.handles)?;
            out.push_slices(
                state,
                player,
                chance,
                &self.value,
                self.slots.iter().copied(),
                &self.reward,
                response.discount,
            );
        }
        self.replies.clear();
        Ok(())
    }
}
