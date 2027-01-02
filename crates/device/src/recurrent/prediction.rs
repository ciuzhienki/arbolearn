//! Re-encode states and mask policy logits before search.

use crate::Error;

/// One initial prediction. Every item in a model has the same nonzero widths.
#[derive(Clone, Debug)]
pub struct Prediction<S = Vec<f64>> {
    pub state: S,
    pub player: usize,
    pub chance: bool,
    pub value: Vec<f64>,
    pub priors: Vec<Option<f64>>,
}

impl<S> Prediction<S> {
    /// Re-encode only the state, keeping the player, chance flag, priors, and value. For example, a GPU model may use bitboards for the same roots as a host model with a richer board type.
    pub fn map_state<T>(self, encode: impl FnOnce(S) -> T) -> Prediction<T> {
        Prediction {
            state: encode(self.state),
            player: self.player,
            chance: self.chance,
            priors: self.priors,
            value: self.value,
        }
    }

    /// Apply the legal mask before converting logits to prior weights. Illegal padding can be arbitrary. A legal logit of negative infinity receives zero weight. All negative infinities give the usual uniform decision fallback. To use outcome logits, set `chance` on the result and supply positive mass on at least one outcome.
    ///
    /// # Errors
    ///
    /// Requires aligned nonempty slots, a valid player, finite values, and finite legal logits or negative infinity.
    ///
    /// ```
    /// use arbolearn_device::Prediction;
    /// let p = Prediction::from_logits((), 0, vec![2.], &[true,false,true], vec![5.,1000.,f64::NEG_INFINITY])?;
    /// assert_eq!(p.priors, [Some(1.), None, Some(0.)]);
    /// # Ok::<(),arbolearn_device::Error>(())
    /// ```
    pub fn from_logits(
        state: S,
        player: usize,
        value: Vec<f64>,
        legal: &[bool],
        mut logits: Vec<f64>,
    ) -> Result<Self, Error> {
        if logits.is_empty() || logits.len() != legal.len() || player >= value.len() {
            return Err(Error::Dimensions);
        }
        for (logit, &on) in logits.iter_mut().zip(legal) {
            if !on {
                *logit = f64::NEG_INFINITY;
            }
        }
        if !value.iter().all(|x| x.is_finite()) || !crate::nn::logit_weights(&mut logits) {
            return Err(Error::Model { state: 0 });
        }
        Ok(Self {
            state,
            player,
            chance: false,
            value,
            priors: logits
                .into_iter()
                .zip(legal)
                .map(|(weight, &on)| on.then_some(weight))
                .collect(),
        })
    }
}
