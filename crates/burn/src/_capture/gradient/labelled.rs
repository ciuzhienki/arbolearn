//! One live CUDA tape for learners whose targets are known before a step.
//! Dynamic targets (for example Double DQN) keep their own refresh clock.
use super::{CudaUpdate, Gradient, PrepareCudaUpdate, Snapshot};
use crate::{_network::check_rate, Device, Error};
use burn::optim::ModuleOptimizer;
use burn_cubecl::tensor::CubeTensor;

type Objective<M> = Box<dyn Fn(&M) -> Result<burn::tensor::Tensor<1>, Error> + Send>;

/// Only the recording process needs this closure. During replay the GPU
/// reads the slots directly and the loss runs inside the recorded graph.
pub(crate) struct Private<A: Labelled> {
    pub(crate) layout: A::Layout,
    pub(crate) inputs: A::Sources,
    pub(crate) loss: Objective<A::Model>,
}

/// Map a prepared batch to the slots read by a sealed Burn objective.
/// The model and optimizer form one commit unit. No encoder is cloned.
///
/// # Safety
///
/// Each call to `private` must allocate fresh, disjoint slots. The loss
/// must only read its input slots. It can otherwise use its model
/// argument and temporary tensors. A fixed replay can reuse slot contents.
/// It must never leak a model, a slot or any alias of their storage.
/// Grouped columns have the same ownership rules. Every step must read
/// views of the private slots that are refreshed together on each replay.
pub(crate) unsafe trait Labelled: PrepareCudaUpdate<Report = f32> {
    type Model: Snapshot;
    type Layout;
    type Sources: IntoIterator<Item = CubeTensor> + Into<Vec<CubeTensor>>;

    fn device(&self) -> &Device;
    fn model(&self) -> &Self::Model;
    #[cfg(feature = "profile-rolling")]
    fn rate(&self) -> f64;
    #[cfg(feature = "profile-rolling")]
    fn columns(
        &self,
        _data: &[Self::Batch],
        _width: usize,
    ) -> Result<Option<crate::_capture::groups::sequence::Frames<Self::Model>>, Error> {
        Ok(None)
    }

    fn private(&self, example: &Self::Batch) -> Result<Private<Self>, Error>;
    fn state(&mut self) -> (&mut Self::Model, &mut ModuleOptimizer);
    fn sources(&self, layout: &Self::Layout, batch: &Self::Batch) -> Result<Self::Sources, Error>;
}

pub(crate) struct Replay<M, L> {
    pub(crate) gradient: Gradient<M>,
    pub(crate) layout: L,
}

pub(crate) fn record<A: Labelled>(
    learner: &A,
    example: &A::Batch,
) -> Result<Replay<A::Model, A::Layout>, Error> {
    if !crate::_cube::eager_cuda(learner.device()) {
        return Err(Error::Cuda("recording an update without eager CUDA"));
    }
    let Private {
        inputs,
        loss,
        layout,
    } = learner.private(example)?;
    let gradient = Gradient::record(learner.device(), learner.model(), inputs, loss)?;
    Ok(Replay { gradient, layout })
}

impl<A: Labelled> CudaUpdate<A> for Replay<A::Model, A::Layout> {
    fn update(&mut self, agent: &mut A, batch: &A::Batch, rate: f64) -> Result<f32, Error> {
        self.gradient.check(agent.device())?;
        check_rate(rate)?;
        let fields = agent.sources(&self.layout, batch)?;
        let (model, adam) = agent.state();
        self.gradient.update(model, adam, rate, fields)
    }

    fn fit(&mut self, agent: &mut A, steps: &[(&A::Batch, f64)]) -> Result<Vec<f32>, Error> {
        match steps {
            [] => return Err(Error::EmptyBatch),
            [(batch, rate)] => return self.update(agent, batch, *rate).map(|one| vec![one]),
            _ => {}
        }
        self.gradient.check(agent.device())?;
        // Validate every rate and layout before any launches. Retain only
        // cheap device handles and consume them in submission order.
        let mut ready = Vec::with_capacity(steps.len());
        for &(batch, rate) in steps {
            check_rate(rate)?;
            ready.push((agent.sources(&self.layout, batch)?, rate));
        }
        let (model, adam) = agent.state();
        let mut network = model.clone();
        let mut optimizer = adam.clone();
        let mut inputs = ready.into_iter();
        let losses = self.gradient.fit(steps.len(), |group, _| {
            let (sources, rate) = inputs.next().ok_or(Error::Dimensions)?;
            group.step(&mut network, &mut optimizer, rate, sources)
        })?;
        *model = network;
        *adam = optimizer;
        Ok(losses)
    }
}
