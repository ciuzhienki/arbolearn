//! Validate a frozen MLP once before transferring it or keeping selected outputs.

use super::{Error, MlpWeights, check_width};
use std::ops::Range;

impl MlpWeights {
    pub(crate) fn count(inputs: usize, hidden: usize, outputs: usize) -> Result<usize, Error> {
        for n in [inputs, hidden, outputs] {
            check_width(n)?;
        }
        let width = inputs
            .checked_add(outputs)
            .and_then(|n| n.checked_add(1))
            .ok_or(Error::Dimensions)?;
        let count = hidden
            .checked_mul(width)
            .and_then(|n| n.checked_add(outputs))
            .ok_or(Error::Dimensions)?;
        std::alloc::Layout::array::<f64>(count).map_err(|_| Error::Dimensions)?;
        Ok(count)
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        let data = &self.data;
        let expected = Self::count(self.inputs, self.hidden, self.outputs)?;
        if data.len() != expected {
            return Err(Error::Dimensions);
        }
        if !data.iter().all(|&x| (x as f32).is_finite()) {
            return Err(Error::Output);
        }
        Ok(())
    }

    /// Keep a contiguous range of output columns and all shared features.
    ///
    /// Use this before [importing](super::Mlp::from_weights) a smaller
    /// policy for deployment or comparing fits with identical initial
    /// parameters. The retained outputs start at zero. This copies the
    /// frozen weights without preserving optimizer state. Narrowing a
    /// matrix can change floating-point reduction order on some backends.
    ///
    /// # Errors
    ///
    /// Rejects malformed parameters and empty or out-of-range selections.
    pub fn select_outputs(&self, columns: Range<usize>) -> Result<Self, Error> {
        self.validate()?;
        if columns.is_empty() || columns.end > self.outputs {
            return Err(Error::Dimensions);
        }
        let outputs = columns.len();
        // validate checked the full parameter count, including the hidden bias.
        let (hidden, layer) = self.data.split_at((self.inputs + 1) * self.hidden);
        let mut data = Vec::with_capacity(Self::count(self.inputs, self.hidden, outputs)?);
        data.extend_from_slice(hidden);
        // The output bias forms one more row with the same width.
        for row in layer.chunks_exact(self.outputs) {
            data.extend_from_slice(row.get(columns.clone()).ok_or(Error::Dimensions)?);
        }
        Ok(Self {
            inputs: self.inputs,
            hidden: self.hidden,
            outputs,
            data,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frozen() -> MlpWeights {
        MlpWeights {
            inputs: 1,
            hidden: 2,
            outputs: 4,
            data: (0..16).map(f64::from).collect(),
        }
    }

    #[test]
    fn select_the_same_columns_of_every_weight_row_and_the_bias() -> Result<(), Error> {
        let all = frozen();
        assert_eq!(all.select_outputs(0..4)?, all);
        let part = all.select_outputs(1..3)?;
        assert_eq!(part.data, [0., 1., 2., 3., 5., 6., 9., 10., 13., 14.]);
        assert_eq!(part.select_outputs(1..2)?, all.select_outputs(2..3)?);
        Ok(())
    }

    #[test]
    fn reject_incomplete_or_invalid_sources_even_when_dropped() {
        let mut all = frozen();
        let end = 1;
        for columns in [1..1, 2..end, 2..5, 0..usize::MAX] {
            assert_eq!(all.select_outputs(columns), Err(Error::Dimensions));
        }
        if let Some(x) = all.data.last_mut() {
            *x = f64::INFINITY;
        }
        assert_eq!(all.select_outputs(0..1), Err(Error::Output));
        all.data.pop();
        assert_eq!(all.select_outputs(0..1), Err(Error::Dimensions));
        all.inputs = usize::MAX;
        assert_eq!(all.select_outputs(0..1), Err(Error::Dimensions));
    }
}
