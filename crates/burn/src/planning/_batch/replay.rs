//! Bind policy, mask, and value labels to a shared supervised recording.
use super::{Batch, Device, Encoded, Error, RootValues};
use crate::{
    _capture::{
        Snapshot,
        gradient::{Labelled, Private, policy_inputs, record},
    },
    CudaUpdate, PrepareCudaUpdate,
    planning::{PolicyValue, PreparedBatch},
};
use burn_cubecl::tensor::CubeTensor;

// Keep input slots private so later replays cannot overwrite a cached example.
fn private(data: &Batch, device: &Device) -> Batch {
    let [n, actions] = data.policy.dims();
    let [m, inputs] = data.inputs.observations.dims();
    let [_, players] = data.values.dims();
    Encoded {
        n,
        inputs,
        features: vec![0.; m * inputs],
        illegal: vec![false; n * actions],
        probabilities: vec![1. / actions as f32; n * actions],
        values: vec![0.; n * players],
        root_values: data.root_values.as_ref().map(|(_, weight)| RootValues {
            labels: vec![0.; n * players],
            weight: *weight,
        }),
    }
    .tensors(device)
}

fn inputs(data: &Batch) -> Result<Vec<CubeTensor>, Error> {
    policy_inputs(
        &data.inputs.observations,
        &data.policy,
        &data.values,
        Some(&data.inputs.illegal),
        data.root_values.as_ref().map(|(x, _)| x),
    )
}

// The learner checks head widths and devices. Also match the recorded row counts, pairing, and auxiliary loss.
#[derive(PartialEq)]
pub(crate) struct Layout {
    observations: [usize; 2],
    policy: [usize; 2],
    values: [usize; 2],
    weight: Option<f32>,
}

impl Layout {
    fn of(data: &Batch) -> Self {
        Self {
            observations: data.inputs.observations.dims(),
            policy: data.policy.dims(),
            values: data.values.dims(),
            weight: data.root_values.as_ref().map(|(_, w)| *w),
        }
    }
}

// SAFETY: private allocates fresh inputs, masks and labels. Only the
// sealed loss uses those tensors and the borrowed model during recording.
unsafe impl<M: Snapshot, C> Labelled for PolicyValue<M, C> {
    type Model = M;
    type Layout = Layout;
    type Sources = Vec<CubeTensor>;

    fn device(&self) -> &Device {
        &self.device
    }

    #[cfg(feature = "profile-rolling")]
    fn rate(&self) -> f64 {
        self.rate
    }

    fn model(&self) -> &M {
        &self.network
    }

    fn private(&self, example: &PreparedBatch) -> Result<Private<Self>, Error> {
        self.compatible(example)?;
        let batch = example.data.single().ok_or(Error::Dimensions)?;
        let slots = private(batch, &self.device);
        Ok(Private {
            layout: Layout::of(&slots),
            inputs: inputs(&slots)?,
            loss: Box::new(move |model| slots.clone().loss(model)),
        })
    }

    fn state(&mut self) -> (&mut M, &mut burn::optim::ModuleOptimizer) {
        (&mut self.network, &mut self.optimizer)
    }

    fn sources(&self, layout: &Layout, batch: &PreparedBatch) -> Result<Self::Sources, Error> {
        self.compatible(batch)?;
        let data = batch.data.single().ok_or(Error::Dimensions)?;
        if *layout != Layout::of(data) {
            return Err(Error::Dimensions);
        }
        inputs(data)
    }
}

impl<M: Snapshot, C> PrepareCudaUpdate for PolicyValue<M, C> {
    type Batch = PreparedBatch;
    type Report = f32;

    fn prepare_cuda_update(
        &self,
        example: &Self::Batch,
    ) -> Result<impl CudaUpdate<Self> + use<M, C>, Error> {
        record(self, example)
    }
}

#[cfg(all(test, not(feature = "cpu")))]
#[path = "../../../bench/graph/planning.rs"]
mod tests;

#[cfg(feature = "profile-rolling")]
#[path = "../../../bench/graph/student.rs"]
pub mod student;
