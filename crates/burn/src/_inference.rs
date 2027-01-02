//! Freeze a network once for root scoring, search leaves or policy sampling.
//! Encoders, legality and exploration stay in the caller. Splitting a batch
//! must never change which outputs, masks and random streams belong together.
use crate::{
    _network::{append, check_width, forward, matrix, read, row_buffer},
    Device, Error, Network,
};

mod policy;
pub use policy::ScorePolicy;

// An inference snapshot may own a Burn model, packed filters or a device
// handle confined to its owner thread. Only the constructor chooses the call.
type Infer<M> = fn(&M, Vec<f32>, &Device) -> Result<Vec<f32>, Error>;

#[derive(Clone, Copy, Debug)]
enum Batching {
    Dynamic,
    Padded(usize),
    #[cfg(feature = "cuda-graph")]
    Captured {
        rows: usize,
        independent: bool,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct Inference<M> {
    pub(crate) model: M,
    pub(crate) infer: Infer<M>,
    pub(crate) inputs: usize,
    pub(crate) outputs: usize,
    device: Device,
    batching: Batching,
}

impl<M: Network> Inference<M> {
    pub(crate) fn new(model: &M, device: &Device) -> Self {
        Self {
            model: model.valid(),
            infer: |m, data, device| read(forward(m, matrix(data, m.inputs(), device))?),
            inputs: model.inputs(),
            outputs: model.outputs(),
            device: device.clone(),
            batching: Batching::Dynamic,
        }
    }
}

#[cfg(feature = "cuda-graph")]
impl<M: crate::_capture::Snapshot> Inference<M> {
    pub(crate) fn capture(
        &self,
        ordinal: usize,
        rows: usize,
    ) -> Result<Inference<crate::Captured<M>>, Error> {
        check_width(
            rows.checked_mul(self.inputs.max(self.outputs))
                .ok_or(Error::Dimensions)?,
        )?;
        let graph = crate::Captured::new(&self.model, ordinal, rows)?;
        let mut head = self.prepared(graph, crate::Captured::score);
        head.batching = Batching::Captured {
            rows,
            independent: M::INDEPENDENT_ROWS,
        };
        head.device = Device::cuda(ordinal);
        Ok(head)
    }
}

impl<M> Inference<M> {
    #[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
    pub(crate) fn prepared<N>(&self, model: N, infer: Infer<N>) -> Inference<N> {
        Inference {
            model,
            infer,
            device: self.device.clone(),
            inputs: self.inputs,
            outputs: self.outputs,
            batching: self.batching,
        }
    }

    pub(crate) fn set_batch_size(&mut self, rows: usize) -> Result<(), Error> {
        check_width(
            rows.checked_mul(self.inputs.max(self.outputs))
                .ok_or(Error::Dimensions)?,
        )?;
        #[cfg(feature = "cuda-graph")]
        if let Batching::Captured { rows: n, .. } = self.batching {
            return if rows == n {
                Ok(())
            } else {
                Err(Error::Dimensions)
            };
        }
        self.batching = Batching::Padded(rows);
        Ok(())
    }

    // Validate the complete request before any backend call, including
    // a padded or captured request that spans multiple blocks.
    pub(crate) fn features<S: AsRef<[f32]>>(
        &self,
        rows: impl ExactSizeIterator<Item = Result<S, Error>>,
    ) -> Result<Vec<f32>, Error> {
        let mut features = row_buffer(rows.len(), self.inputs)?;
        for row in rows {
            append(row?.as_ref(), self.inputs, &mut features)?;
        }
        self.scores(features)
    }

    pub(crate) fn scores(&self, features: Vec<f32>) -> Result<Vec<f32>, Error> {
        if features.is_empty() {
            return Ok(Vec::new());
        }
        if self.inputs == 0 || !features.len().is_multiple_of(self.inputs) {
            return Err(Error::Dimensions);
        }
        let count = features.len() / self.inputs;
        let rows = match self.batching {
            Batching::Dynamic => count,
            Batching::Padded(n) => n,
            #[cfg(feature = "cuda-graph")]
            Batching::Captured { rows, .. } => rows,
        };
        let size = rows * self.inputs;
        if count <= rows {
            return self.block(features, rows);
        }
        let mut output = row_buffer(count, self.outputs)?;
        for chunk in features.chunks(size) {
            output.append(&mut self.block(chunk.to_vec(), rows)?);
        }
        Ok(output)
    }

    fn block(&self, mut data: Vec<f32>, rows: usize) -> Result<Vec<f32>, Error> {
        let count = data.len() / self.inputs;
        // Other networks can mix rows or be undefined on a zero input.
        #[cfg(feature = "cuda-graph")]
        let rows = match self.batching {
            Batching::Captured {
                independent: true, ..
            } => count,
            _ => rows,
        };
        let size = rows * self.inputs;
        let required = rows.checked_mul(self.outputs).ok_or(Error::Dimensions)?;
        data.try_reserve_exact(size - data.len())
            .map_err(|_| Error::Dimensions)?;
        // Repeating valid rows also supports models undefined on all-zero input.
        while data.len() < size {
            data.extend_from_within(..data.len().min(size - data.len()));
        }
        let mut output = (self.infer)(&self.model, data, &self.device)?;
        if output.len() != required {
            return Err(Error::Output);
        }
        output.truncate(count * self.outputs);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn a_failed_block_exposes_no_partial_prediction_and_does_not_affect_the_next_batch() {
        let mut head = Inference {
            model: RefCell::new(Vec::new()),
            infer: |calls, input, _| {
                calls.borrow_mut().push(input.clone());
                if input.contains(&7.) {
                    return Err(Error::Output);
                }
                Ok(input.as_chunks::<2>().0.iter().map(|[_, y]| *y).collect())
            },
            inputs: 2,
            outputs: 1,
            batching: Batching::Dynamic,
            device: crate::default_device(),
        };
        assert_eq!(head.scores(vec![]), Ok(vec![]));
        assert_eq!(head.scores(vec![3.]), Err(Error::Dimensions));
        assert!(head.model.borrow().is_empty());
        assert_eq!(head.set_batch_size(0), Err(Error::Dimensions));
        head.set_batch_size(3).unwrap();
        let good = Ok([1., 2.]);
        for (last, expected) in [
            (Err(Error::ActionSlot), Error::ActionSlot),
            (Ok([0., f32::INFINITY]), Error::Observation),
        ] {
            let rows = [good, good, good, last].into_iter();
            assert_eq!(head.features(rows), Err(expected));
            assert!(head.model.borrow().is_empty());
        }
        assert_eq!(
            head.scores((1..=8).map(|x| x as f32).collect()),
            Err(Error::Output)
        );
        let input = [Ok([3., 4.]), Ok([5., 6.])];
        assert_eq!(head.features(input.into_iter()), Ok(vec![4., 6.]));
        assert_eq!(
            &*head.model.borrow(),
            &[
                vec![1., 2., 3., 4., 5., 6.],
                vec![7., 8., 7., 8., 7., 8.],
                vec![3., 4., 5., 6., 3., 4.],
            ]
        );
    }
}
