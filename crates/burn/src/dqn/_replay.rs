//! Reuse the supervised tape while keeping root targets and target sync live.
use super::{
    _batch::{Actions, Batch, Target},
    Dqn, Error, PreparedBatch, Update,
};
use crate::{
    _capture::{
        Snapshot,
        gradient::{Gradient, matrix},
    },
    _cube::{Import, raw},
    CudaUpdate, Device, PrepareCudaUpdate,
};
use burn::{
    backend::Cuda,
    tensor::{Int, Tensor, TensorData},
};
use burn_cubecl::tensor::CubeTensor;

fn indices(x: &Tensor<2, Int>) -> Result<CubeTensor, Error> {
    let tensor = x
        .clone()
        .inner()
        .try_into_primitive::<Cuda>()
        .map_err(|_| Error::Dimensions)?;
    Cuda::indices(tensor).ok_or(Error::Dimensions)
}

fn inputs(actions: &Actions, labels: &Tensor<2>) -> Result<[CubeTensor; 3], Error> {
    Ok([
        matrix(&actions.current)?,
        indices(&actions.taken)?,
        raw(labels).ok_or(Error::Dimensions)?,
    ])
}

pub(super) struct Replay<M> {
    gradient: Gradient<M>,
    rows: usize,
}

impl<M: Snapshot> Replay<M> {
    pub(super) fn record(initial: &M, device: &Device, rows: usize) -> Result<Self, Error> {
        if !crate::_cube::eager_cuda(device) {
            return Err(Error::Cuda("recording an update without eager CUDA"));
        }
        if rows == 0 {
            return Err(Error::EmptyBatch);
        }
        rows.checked_mul(initial.inputs().max(initial.outputs()))
            .and_then(|n| std::alloc::Layout::array::<f32>(n).ok())
            .ok_or(Error::Dimensions)?;
        let train = &device.clone().autodiff();
        let actions = Actions {
            current: Tensor::zeros([rows, initial.inputs()], train),
            taken: Tensor::from_data(TensorData::new(vec![0i32; rows], [rows, 1]), train),
        };
        let labels = Tensor::zeros([rows, 1], device);
        let gradient = Gradient::record(device, initial, inputs(&actions, &labels)?, |model| {
            actions.loss(model, labels.clone(), None)
        })?;
        Ok(Self { gradient, rows })
    }

    fn checked<'a>(
        &self,
        agent: &mut Dqn<M>,
        batch: &'a PreparedBatch,
        rate: f64,
    ) -> Result<&'a Batch, Error> {
        agent.at_rate(rate).validate()?;
        agent.compatible(batch)?;
        if batch.rows() != self.rows {
            return Err(Error::Dimensions);
        }
        batch.data.single().ok_or(Error::Dimensions)
    }
}

impl<M: Snapshot> CudaUpdate<Dqn<M>> for Replay<M> {
    fn update(
        &mut self,
        agent: &mut Dqn<M>,
        batch: &PreparedBatch,
        rate: f64,
    ) -> Result<Update, Error> {
        self.gradient.check(&agent.device)?;
        let data = self.checked(agent, batch, rate)?;
        let targets = data.targets(&agent.online, Some(Target::Independent(&agent.target)))?;
        let loss = self.gradient.update(
            &mut agent.online,
            &mut agent.optimizer,
            rate,
            inputs(&data.actions, &targets)?,
        )?;
        Ok(agent.finish(loss, None))
    }

    fn fit(
        &mut self,
        agent: &mut Dqn<M>,
        steps: &[(&PreparedBatch, f64)],
    ) -> Result<Vec<Update>, Error> {
        match steps {
            [] => return Err(Error::EmptyBatch),
            [(batch, rate)] => return self.update(agent, batch, *rate).map(|one| vec![one]),
            _ => {}
        }
        self.gradient.check(&agent.device)?;
        if agent.updates.checked_add(steps.len() as u64).is_none() {
            return Err(Error::InvalidInterval);
        }
        for &(batch, rate) in steps {
            self.checked(agent, batch, rate)?;
        }

        let mut staged = agent.stage();
        let mut reports: Vec<Update> = Vec::with_capacity(steps.len());
        let losses = self.gradient.fit(steps.len(), |group, i| {
            let &(batch, rate) = steps.get(i).ok_or(Error::Dimensions)?;
            let data = batch.data.single().ok_or(Error::Dimensions)?;
            // Only a copy within this fit proves equality after a restore or manual override.
            let target = if reports.last().is_some_and(|u| u.synced) {
                Target::Synchronized(&staged.target)
            } else {
                Target::Independent(&staged.target)
            };
            // A host prior projection still reads predictions here.
            let targets = data.targets(&staged.online, Some(target))?;
            group.step(
                &mut staged.online,
                &mut staged.optimizer,
                rate,
                inputs(&data.actions, &targets)?,
            )?;
            reports.push(staged.finish(0., None));
            Ok(())
        })?;
        if losses.len() != steps.len() || reports.len() != steps.len() {
            return Err(Error::Output);
        }
        for (report, loss) in reports.iter_mut().zip(losses) {
            report.loss = loss;
        }
        *agent = staged;
        Ok(reports)
    }
}

impl<M: Snapshot> PrepareCudaUpdate for Dqn<M> {
    type Batch = PreparedBatch;
    type Report = Update;

    fn prepare_cuda_update(
        &self,
        example: &Self::Batch,
    ) -> Result<impl CudaUpdate<Self> + use<M>, Error> {
        self.compatible(example)?;
        example.data.single().ok_or(Error::Dimensions)?;
        Replay::record(&self.online, &self.device, example.rows())
    }
}
