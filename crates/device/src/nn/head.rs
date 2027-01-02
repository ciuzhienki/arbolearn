//! The same frozen actor and critic for finite and live decision states.

use crate::{Error, Prediction};

/// A frozen Burn MLP export for live CPU predictions, for example in a
/// [`crate::BatchedModel`] callback. The native table and the compiled device kernel use the same [`super::mlp()`] layout and arithmetic.
#[derive(Debug, Clone)]
pub struct Mlp {
    inputs: usize,
    actions: usize,
    players: usize,
    weights: Vec<f64>,
}

impl Mlp {
    pub(crate) fn validate(
        inputs: usize,
        actions: usize,
        players: usize,
        weights: &[f64],
    ) -> Result<(), Error> {
        if super::relu::width(inputs, actions, players, weights.len()) == 0
            || !weights.iter().all(|x| x.is_finite())
        {
            return Err(Error::Dimensions);
        }
        Ok(())
    }

    /// Store one input matrix, hidden bias, output matrix, and output bias.
    /// The last `players` outputs are values in fixed player order.
    ///
    /// # Errors
    ///
    /// Requires compatible nonzero dimensions, at least one hidden unit and finite parameters.
    pub fn new(
        inputs: usize,
        actions: usize,
        players: usize,
        weights: Vec<f64>,
    ) -> Result<Self, Error> {
        Self::validate(inputs, actions, players, &weights)?;
        Ok(Self {
            inputs,
            actions,
            players,
            weights,
        })
    }

    /// Score one live decision, masking illegal logits before computing weights.
    /// Supply real rewards and terminal payoffs separately in the callback.
    ///
    /// ```
    /// use arbolearn_device::nn::Mlp;
    /// // h = relu(x), logits [h, 1000h], value 3h.
    /// let head = Mlp::new(1, 2, 1, vec![1., 0., 1., 1000., 3., 0., 0., 0.])?;
    /// let root = head.predict("root", 0, &[2.], &[true, false])?;
    /// assert_eq!(root.priors, [Some(1.), None]);
    /// assert_eq!(root.value, [6.]);
    /// # Ok::<(), arbolearn_device::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects invalid players, incompatible features or masks, empty decisions and non-finite network inputs or outputs.
    pub fn predict<S>(
        &self,
        state: S,
        player: usize,
        features: &[f64],
        legal: &[bool],
    ) -> Result<Prediction<S>, Error> {
        if features.len() != self.inputs
            || legal.len() != self.actions
            || player >= self.players
            || !legal.contains(&true)
        {
            return Err(Error::Dimensions);
        }
        let mut logits = vec![0.; self.actions];
        let mut values = vec![0.; self.players];
        if !features.iter().all(|v| v.is_finite())
            || !super::mlp(&self.weights, features, &mut logits, &mut values)
        {
            return Err(Error::Model { state: 0 });
        }
        Prediction::from_logits(state, player, values, legal, logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_bad_shapes_masks_and_arithmetic_without_poisoning_predictions() {
        for dims in [
            (0, 1, 1),
            (1, 1, 0),
            (1, 0, 1),
            (usize::MAX, 1, 1),
            (1, usize::MAX, 1),
        ] {
            assert!(Mlp::new(dims.0, dims.1, dims.2, vec![0.; 6]).is_err());
        }
        for weights in [vec![], vec![0.; 2], vec![1.; 5], vec![f64::NAN; 6]] {
            assert!(Mlp::new(1, 1, 1, weights).is_err());
        }
        let net = Mlp::new(1, 1, 1, vec![2., 0., 1., 3., 0., 0.]).unwrap();
        for (player, x, legal) in [
            (1, 1., true),
            (0, 1., false),
            (0, f64::MAX, true),
            (0, f64::NEG_INFINITY, true),
        ] {
            assert!(net.predict((), player, &[x], &[legal]).is_err());
        }
        assert!(net.predict((), 0, &[1., 0.], &[true]).is_err());
        assert!(net.predict((), 0, &[1.], &[true, false]).is_err());
        let p = net.predict(7, 0, &[2.], &[true]).unwrap();
        assert_eq!((p.state, p.value, p.priors), (7, vec![12.], vec![Some(1.)]));
    }
}
