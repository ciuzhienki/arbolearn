//! Pad between batches so a graph can read aligned views of resident fields.
use super::{
    Actions, Batch, CubeTensor, Error, Inputs, Int, Readout, RootRule, Successors, Support, Tensor,
    indices,
};
use crate::_capture::groups::sequence::column::{Column, floats, layout};
use crate::dqn::Rule;

struct Continuation {
    next: Column,
    order: Column<Int>,
    weights: Column,
    selector: Rule,
}

pub(in crate::dqn) struct Stack {
    // The first column carries the observation rows alone or a full
    // online projection. An independent child column serves the critic.
    states: Column,
    taken: Column<Int>,
    base: Column,
    live: Option<Continuation>,
}

pub(in crate::dqn) struct View {
    pub(in crate::dqn) batch: Batch,
    #[cfg(feature = "cube-lt")]
    pub(in crate::dqn) joint: Option<Tensor<2>>,
}

impl Stack {
    pub(in crate::dqn) fn pack(rows: &[Batch]) -> Result<Self, Error> {
        let sample = rows.first().ok_or(Error::EmptyBatch)?;
        let mut next = Vec::new();
        let mut order = Vec::new();
        let mut weights = Vec::new();
        let mut data = Vec::new();
        for row in rows {
            if row.uses_target() != sample.uses_target() {
                return Err(Error::Dimensions);
            }
            data.extend(row.recorded_inputs()?);
            if let Some(live) = &row.successors {
                if sample
                    .successors
                    .as_ref()
                    .is_none_or(|s| s.selector != live.selector)
                {
                    return Err(Error::Dimensions);
                }
                next.push(live.next.clone());
                order.push(live.argmax_order()?.clone());
                weights.push(live.weights.clone());
            }
        }
        let client = &data.first().ok_or(Error::Dimensions)?.client;
        client
            .check(data.iter().map(|x| &x.handle))
            .map_err(|_| Error::Cuda("checking replay sources"))?;
        let bytes =
            usize::try_from(client.properties().memory.alignment).map_err(|_| Error::Dimensions)?;
        if !bytes.is_power_of_two() {
            return Err(Error::Dimensions);
        }
        let align = (bytes / size_of::<f32>()).max(1);
        let live = sample
            .successors
            .as_ref()
            .map(|item| {
                Ok::<_, Error>(Continuation {
                    selector: item.selector,
                    next: Column::pack(next, align, floats)?,
                    order: Column::pack(order, align, indices)?,
                    weights: Column::pack(weights, align, floats)?,
                })
            })
            .transpose()?;
        Ok(Self {
            states: Column::pack(Self::states(rows, sample, align)?, align, floats)?,
            taken: Column::pack(
                rows.iter().map(|r| r.actions.taken.clone()).collect(),
                align,
                indices,
            )?,
            base: Column::pack(rows.iter().map(|r| r.base.clone()).collect(), align, floats)?,
            live,
        })
    }
    fn states(rows: &[Batch], sample: &Batch, align: usize) -> Result<Vec<Tensor<2>>, Error> {
        let separate = || rows.iter().map(|row| row.actions.current.clone()).collect();
        // Capacity includes the padding between steps. A combined column can
        // exceed the device's offset range even if both inputs fit separately.
        let [n, width] = sample.actions.current.dims();
        if n.checked_mul(2)
            .is_none_or(|m| layout([m, width], rows.len(), align).is_err())
        {
            return Ok(separate());
        }
        #[cfg(feature = "cube-lt")]
        {
            let Some(live) = &sample.successors else {
                return Ok(separate());
            };
            let [_, outputs] = live.argmax_order()?.dims();
            if layout([n, outputs], 2, 1).is_err() {
                return Ok(separate());
            }
            let device = sample.base.device();
            let mut states = Vec::with_capacity(rows.len());
            for row in rows {
                let Some(all) = row.joint_rows(&device)? else {
                    return Ok(separate());
                };
                states.push(all);
            }
            Ok(states)
        }
        #[cfg(not(feature = "cube-lt"))]
        Ok(separate())
    }

    pub(in crate::dqn) fn recorded_inputs(&self) -> Result<Vec<CubeTensor>, Error> {
        let mut slots = vec![
            self.states.tensor()?,
            self.taken.tensor()?,
            self.base.tensor()?,
        ];
        if let Some(l) = &self.live {
            slots.extend([l.next.tensor()?, l.order.tensor()?, l.weights.tensor()?]);
        }
        Ok(slots)
    }
    pub(in crate::dqn) fn private_snapshot(&self) -> Result<Self, Error> {
        let value = Self {
            states: self.states.empty(),
            taken: self.taken.empty(),
            base: self.base.empty(),
            live: self.live.as_ref().map(|l| Continuation {
                next: l.next.empty(),
                order: l.order.empty(),
                weights: l.weights.empty(),
                selector: l.selector,
            }),
        };
        let mut copy = Inputs::default();
        for (dst, src) in value.recorded_inputs()?.iter().zip(self.recorded_inputs()?) {
            copy.push(dst, src)?;
        }
        copy.upload(|| Ok(()))?;
        Ok(value)
    }

    // Resolve views before recording. A copy here would freeze the first
    // group's data, so verify the final reshaped handles, not just narrow.
    pub(in crate::dqn) fn views(&self, width: usize) -> Result<Vec<View>, Error> {
        let slots = self.recorded_inputs()?;
        let id = |t: &CubeTensor| t.handle.memory.clone().binding().id();
        (0..width)
            .map(|index| {
                let view = self.span(index)?;
                let inputs = view.batch.recorded_inputs()?;
                if slots.len() != inputs.len()
                    || slots
                        .iter()
                        .zip(inputs)
                        .any(|(slot, value)| id(slot) != id(&value))
                {
                    return Err(Error::Cuda("expected shared storage for a replay view"));
                }
                Ok(view)
            })
            .collect()
    }

    fn span(&self, index: usize) -> Result<View, Error> {
        let states = self.states.get(index)?;
        #[cfg(feature = "cube-lt")]
        let (current, joint) = {
            let n = self.base.dims[0];
            if states.dims()[0] == n {
                (states, None)
            } else {
                if n.checked_mul(2) != Some(states.dims()[0]) {
                    return Err(Error::Dimensions);
                }
                let prefix = crate::_network::dense::first(&states, n).autodiff();
                (prefix, Some(states))
            }
        };
        #[cfg(not(feature = "cube-lt"))]
        let current = states;
        Ok(View {
            #[cfg(feature = "cube-lt")]
            joint,
            batch: Batch {
                actions: Actions {
                    current,
                    taken: self.taken.get(index)?,
                },
                base: self.base.get(index)?,
                successors: self
                    .live
                    .as_ref()
                    .map(|l| {
                        Ok::<_, Error>(Successors {
                            selector: l.selector,
                            support: Support::Order(l.order.get(index)?),
                            next: l.next.get(index)?,
                            root: Readout::Weighted(RootRule::Argmax),
                            weights: l.weights.get(index)?,
                            restore: None,
                        })
                    })
                    .transpose()?,
            },
        })
    }
}

#[test]
fn capacity_includes_alignment_and_rejects_only_the_combined_column() {
    assert_eq!(layout([3, 5], 2, 16).ok(), Some((16, 31)));
    assert!(layout([1024, 65536], 8, 64).is_ok());
    assert!(layout([2048, 65536], 8, 64).is_err());
    assert!(layout([usize::MAX, 2], 1, 64).is_err());
    assert!(layout([1024, 600_000], 1, 1).is_ok());
    assert!(layout([1024, 600_000], 2, 1).is_err());
}
