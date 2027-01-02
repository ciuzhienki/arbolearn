//! Center known chance outcomes before either CPU search or device upload.

use super::{Error, Table};
use arbolearn::utility::Backup;

impl Table {
    /// Correct each positive-probability chance outcome by its expected one-step return minus its own one-step return. The expected reward stays unchanged per player. The conditional reward and return distribution can change. Use only for risk-neutral planning.
    ///
    /// This is the table counterpart of [`arbolearn::rl::planning::FiniteModel::center_chance`]. A supplied afterstate prediction may differ from the one-step mean. Keep that prediction in the ordinary search blend and compute the correction from the outgoing edges alone. Use after setting all network predictions.
    ///
    /// # Errors
    ///
    /// Rejects non-finite intermediate values or rewards.
    pub fn center_chance(mut self) -> Result<Self, Error> {
        if !self.stochastic {
            return Ok(self);
        }
        let step = self.players + 1;

        let data = std::sync::Arc::make_mut(&mut self.data);
        let mut mean = vec![0.; self.players];
        for (state, index) in self.index.chunks_exact(self.actions + 2).enumerate() {
            let [_, 1, children @ ..] = index else {
                continue;
            };
            let start = state * self.actions;
            let slots = children
                .iter()
                .enumerate()
                .map(|(i, &next)| (start + i, next as usize * self.players))
                .filter(|&(i, _)| self.weights.get(i).is_some_and(|&w| w > 0.));
            mean.fill(0.);
            for (i, child) in slots.clone() {
                let edge = i * step;
                let p = *self.weights.get(i).ok_or(Error::Dimensions)?;
                let Some(&[discount, ref rewards @ ..]) = data.get(edge..edge + step) else {
                    return Err(Error::Dimensions);
                };
                let values = self
                    .values
                    .get(child..child + self.players)
                    .ok_or(Error::Dimensions)?;
                for ((expected, &reward), &value) in mean.iter_mut().zip(rewards).zip(values) {
                    *expected += p * Backup { reward, discount }.apply(value);
                }
            }
            for (i, child) in slots {
                let edge = i * step;
                let discount = *data.get(edge).ok_or(Error::Dimensions)?;
                for (player, &expected) in mean.iter().enumerate() {
                    let value = *self.values.get(child + player).ok_or(Error::Dimensions)?;
                    let path = Backup::from_target(expected, value, discount);
                    if !path.reward.is_finite() {
                        return Err(Error::Model { state });
                    }
                    *data.get_mut(edge + 1 + player).ok_or(Error::Dimensions)? = path.reward;
                }
            }
        }
        Ok(self)
    }
}
