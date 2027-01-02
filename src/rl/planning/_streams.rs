//! Search and policy sampling share the caller's stream. Keep the working
//! state next to its observation and publish it only after the whole call succeeds.

use super::{BatchInput, Rng};
use crate::{rl::PolicyBatch, root::PolicyCost};

/// A borrowed observation and the working stream of a tree search.
/// The caller's stream changes only after the entire batch succeeds.
pub struct Lane<'a, O> {
    pub(super) observation: &'a O,
    pub(super) rng: Rng,
    caller: Option<&'a mut Rng>,
}

impl<'a, O> Lane<'a, O> {
    /// Access the observation and the temporary stream independently.
    pub fn parts(&mut self) -> (&'a O, &mut Rng) {
        (self.observation, &mut self.rng)
    }

    pub(super) fn new(observation: &'a O, caller: &'a mut Rng) -> Self {
        Self {
            observation,
            rng: caller.clone(),
            caller: Some(caller),
        }
    }

    // Replay and model inspection own a fresh stream. They use the same search
    // routine as collection and have no external stream to update.
    pub(super) fn seeded(observation: &'a O, seed: u64) -> Self {
        Self {
            observation,
            rng: Rng::new(seed),
            caller: None,
        }
    }

    pub(super) fn commit(self) {
        if let Some(caller) = self.caller {
            *caller = self.rng;
        }
    }

    pub(super) fn one<T, E>(
        observation: &'a O,
        caller: &'a mut Rng,
        missing: E,
        plan: impl FnOnce(&mut [Self]) -> Result<PolicyBatch<T>, E>,
    ) -> Result<(T, PolicyCost), E> {
        let mut lane = Self::new(observation, caller);
        let mut rows = plan(std::slice::from_mut(&mut lane))?.into_rows();
        let row = rows.next().filter(|_| rows.len() == 0).ok_or(missing)?;
        lane.commit();
        Ok(row)
    }

    pub(super) fn batch<T, E>(
        inputs: &'a mut [BatchInput<O>],
        missing: E,
        plan: impl FnOnce(&mut [Self]) -> Result<PolicyBatch<T>, E>,
    ) -> Result<PolicyBatch<T>, E> {
        let mut lanes: Vec<_> = inputs
            .iter_mut()
            .map(|input| {
                let (obs, rng) = input.parts();
                Self::new(obs, rng)
            })
            .collect();
        let rows = plan(&mut lanes)?;
        if rows.len() != lanes.len() {
            return Err(missing);
        }
        for lane in lanes {
            lane.commit();
        }
        Ok(rows)
    }
}
