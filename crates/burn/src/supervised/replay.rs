//! Bind real or categorical targets to a reusable Burn gradient.
use super::{Batch, Heads, PreparedBatch, Supervised, matrix};
#[cfg(feature = "profile-rolling")]
use crate::_capture::groups::sequence::column::{Column, floats};
use crate::{
    _capture::{
        Snapshot,
        gradient::{Labelled, Private, matrix as raw, record},
    },
    CudaUpdate, Device, Error, PrepareCudaUpdate,
};
use burn::optim::ModuleOptimizer;
use burn_cubecl::tensor::CubeTensor;

fn inputs(batch: &Batch) -> Result<[CubeTensor; 2], Error> {
    Ok([raw(&batch.features)?, raw(&batch.targets)?])
}

impl<M: crate::Network> Supervised<M> {
    fn placeholder(&self, example: &PreparedBatch) -> Result<Batch, Error> {
        self.compatible(example)?;
        example.data.single().ok_or(Error::Dimensions)?;
        // Allocate independent slots. Never write to the caller's retained
        // example. The prepared layout already bounds both products.
        let [n, m] = example.dimensions;
        let rows = example.rows();
        let device = self.device.clone().autodiff();
        // Give each categorical head unit mass even on the setup passes.
        let mut target = Vec::with_capacity(m);
        self.objective.append_target(&vec![1.; m], m, &mut target)?;
        Ok(Batch {
            features: matrix(vec![0.; rows * n], n, &device),
            targets: matrix(target.repeat(rows), m, &device),
        })
    }
}

// SAFETY: matrix uploads new private features and targets for each call.
// The packed variant creates two separate private columns and verifies
// that each loss reads views of exactly those allocations.
// The objective owns only these tensors and a copy of the loss kind.
unsafe impl<M: Snapshot> Labelled for Supervised<M> {
    type Model = M;
    type Layout = (usize, Heads);
    type Sources = [CubeTensor; 2];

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
        let data = self.placeholder(example)?;
        let objective = self.objective.clone();
        Ok(Private {
            layout: (example.rows(), objective.clone()),
            inputs: inputs(&data)?,
            loss: Box::new(move |model| objective.loss(data.clone(), model)),
        })
    }

    #[cfg(feature = "profile-rolling")]
    fn columns(
        &self,
        data: &[PreparedBatch],
        width: usize,
    ) -> Result<Option<crate::_capture::groups::sequence::Frames<M>>, Error> {
        use crate::_capture::groups::{Batches, sequence::Frames};
        Batches::check(data.len(), width)?;
        let example = data.first().ok_or(Error::EmptyBatch)?;
        let layout = (example.rows(), self.objective.clone());
        let [n, m] = example.dimensions;
        let mut handles = Vec::with_capacity(2 * data.len());
        let mut rows = Vec::with_capacity(data.len());
        for batch in data {
            handles.extend(self.sources(&layout, batch)?);
            let row = batch.data.single().ok_or(Error::Dimensions)?;
            // Flattening must not hide a group with the wrong matrix shapes.
            if row.features.dims() != [layout.0, n] || row.targets.dims() != [layout.0, m] {
                return Err(Error::Dimensions);
            }
            rows.push(row);
        }
        let align = alignment(&handles)?;
        let mut sources = Vec::with_capacity(data.len() / width);
        for group in rows.chunks_exact(width) {
            let [x, y] = pack(group, align)?;
            sources.push(vec![x.tensor()?, y.tensor()?]);
        }

        // Use valid neutral targets during warmup. An invalid *update* on a
        // later group must fail at the same loss barrier as ordinary replay.
        let blank = self.placeholder(example)?;
        let [x, y] = pack(&vec![&blank; width], align)?;
        let slots = vec![x.tensor()?, y.tensor()?];
        let mut frames = Frames {
            batches: Batches {
                width,
                slots,
                sources,
            },
            losses: Vec::with_capacity(width),
        };
        let id = |t: &CubeTensor| t.handle.memory.clone().binding().id();
        for i in 0..width {
            let batch = Batch {
                features: x.get(i)?,
                targets: y.get(i)?,
            };
            // A reshape that materializes a copy would keep reading the
            // warmup data even after a successful refresh of the columns.
            if frames
                .batches
                .slots
                .iter()
                .zip(inputs(&batch)?)
                .any(|(slot, view)| id(slot) != id(&view))
            {
                return Err(Error::Cuda("expected shared storage for a replay view"));
            }
            let objective = self.objective.clone();
            frames
                .losses
                .push(Box::new(move |model| objective.loss(batch.clone(), model)));
        }
        Ok(Some(frames))
    }

    fn state(&mut self) -> (&mut M, &mut ModuleOptimizer) {
        (&mut self.network, &mut self.optimizer)
    }

    fn sources(
        &self,
        layout: &Self::Layout,
        batch: &PreparedBatch,
    ) -> Result<Self::Sources, Error> {
        self.compatible(batch)?;
        if batch.rows() != layout.0 || self.objective != layout.1 {
            return Err(Error::Dimensions);
        }
        inputs(batch.data.single().ok_or(Error::Dimensions)?)
    }
}

#[cfg(feature = "profile-rolling")]
fn alignment(fields: &[CubeTensor]) -> Result<usize, Error> {
    use cubecl_environment::stream::StreamId;

    // Check the original tensors before any packing can mask an incompatible
    // stream, a device mismatch or a failed upload.
    let first = fields.first().ok_or(Error::EmptyBatch)?;
    if fields.iter().any(|field| {
        field.device != first.device
            || field.handle.service != first.handle.service
            || field.handle.service != field.client.service_id()
            || field.handle.stream != StreamId::current()
    }) {
        return Err(Error::Dimensions);
    }
    let client = &first.client;
    client
        .check(fields.iter().map(|field| &field.handle))
        .map_err(|_| Error::Cuda("checking replay sources"))?;
    let bytes =
        usize::try_from(client.properties().memory.alignment).map_err(|_| Error::Dimensions)?;
    if !bytes.is_power_of_two() {
        return Err(Error::Dimensions);
    }
    Ok((bytes / size_of::<f32>()).max(1))
}

#[cfg(feature = "profile-rolling")]
fn pack(rows: &[&Batch], align: usize) -> Result<[Column; 2], Error> {
    let features = rows.iter().map(|row| row.features.clone()).collect();
    let targets = rows.iter().map(|row| row.targets.clone()).collect();
    Ok([
        Column::pack(features, align, floats)?,
        Column::pack(targets, align, floats)?,
    ])
}

impl<M: Snapshot> PrepareCudaUpdate for Supervised<M> {
    type Batch = PreparedBatch;
    type Report = f32;

    fn prepare_cuda_update(
        &self,
        example: &PreparedBatch,
    ) -> Result<impl CudaUpdate<Self> + use<M>, Error> {
        record(self, example)
    }
}
