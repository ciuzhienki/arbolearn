//! Host-only experiment. Capture only the private stream's packed forward pass.
use super::{Buffers, CudaResidual, CudaSlice, Error, Plan};
use crate::ResidualConfig;
use cudarc::driver::CudaGraph;

mod checks;
mod profile;

struct Fixed<'a> {
    model: &'a CudaResidual,
    active: Option<Box<Batch>>,
}

struct Batch {
    // The recording dies before every device address it references.
    graph: Option<CudaGraph>,
    plan: Plan,
    buffers: Buffers,
    workspace: CudaSlice<u8>,
    input: Vec<f32>,
    output: Vec<f32>,
    warm: bool,
}

// An unresolved transfer can own host memory too. On any interrupted
// submission, disable the batch. Keep it and an extra weight owner alive
// even across a panic or a failure of both completion checks.
struct Pending<'a> {
    model: &'a CudaResidual,
    slot: &'a mut Option<Box<Batch>>,
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        use std::mem::ManuallyDrop;
        let held = ManuallyDrop::new((self.slot.take(), self.model.weights.clone()));
        let s = &self.model.stream;
        if s.synchronize().is_ok() || s.context().synchronize().is_ok() {
            drop(ManuallyDrop::into_inner(held));
        }
    }
}

fn bind(model: &CudaResidual) -> Result<(), Error> {
    model
        .stream
        .context()
        .bind_to_thread()
        .map_err(|_| Error::Cuda("binding host model"))
}

impl<'a> Fixed<'a> {
    fn new(model: &'a CudaResidual, rows: usize) -> Result<Self, Error> {
        if rows == 0 {
            return Err(Error::Dimensions);
        }
        bind(model)?;
        let plan = Plan::new(model, rows)?;
        let buffers = Buffers::new(model, &plan)?;
        let workspace = model
            .stream
            .alloc_zeros(plan.bytes)
            .map_err(|_| Error::Cuda("reserving host workspace"))?;
        let input = crate::_network::row_buffer(1, plan.in_len)?;
        Ok(Self {
            model,
            active: Some(Box::new(Batch {
                graph: None,
                plan,
                buffers,
                workspace,
                input,
                output: Vec::new(),
                warm: false,
            })),
        })
    }

    fn ready(&self) -> Result<&Batch, Error> {
        self.active
            .as_deref()
            .ok_or(Error::Cuda("disabled host batch"))
    }

    fn guarded(
        &mut self,
        submit: impl FnOnce(&mut Batch, &CudaResidual) -> Result<(), Error>,
    ) -> Result<&mut Batch, Error> {
        let model = self.model;
        bind(model)?;
        let _serial = model
            .cache
            .try_borrow_mut()
            .map_err(|_| Error::Cuda("concurrent inference"))?;
        let guard = Pending {
            model,
            slot: &mut self.active,
        };
        let batch = guard
            .slot
            .as_deref_mut()
            .ok_or(Error::Cuda("disabled host batch"))?;
        submit(batch, model)?;
        model
            .stream
            .synchronize()
            .map_err(|_| Error::Cuda("waiting for host inference"))?;
        std::mem::forget(guard);
        self.active
            .as_deref_mut()
            .ok_or(Error::Cuda("disabled host batch"))
    }

    fn capture(&mut self) -> Result<(), Error> {
        let batch = self.ready()?;
        if batch.graph.is_some() {
            return Ok(());
        }
        if !batch.warm {
            return Err(Error::Cuda("warm up the fixed shape before capture"));
        }
        self.guarded(|b, model| {
            b.graph = Some(super::super::graph::capture(&model.stream, || {
                b.buffers.forward(model, &b.plan, &mut b.workspace)
            })?);
            Ok(())
        })?;
        Ok(())
    }

    fn predict(&mut self, data: &[f32], replay: bool) -> Result<Vec<f32>, Error> {
        let batch = self.ready()?;
        if data.len() != batch.plan.in_len || data.iter().any(|x| !x.is_finite()) {
            return Err(Error::Observation);
        }
        if replay && batch.graph.is_none() {
            return Err(Error::Cuda("host graph not captured"));
        }
        let c = self.model.config;
        let batch = self.guarded(|b, model| {
            b.input.clear();
            model.mode.append_inputs(c, data, &mut b.input);
            b.output = super::super::buffer(1, b.plan.out_len)?;
            let stream = &model.stream;
            stream
                .memcpy_htod(&b.input, &mut b.buffers.features)
                .map_err(|_| Error::Cuda("input upload"))?;
            if replay {
                b.graph
                    .as_ref()
                    .ok_or(Error::Cuda("missing graph"))?
                    .launch()
                    .map_err(|_| Error::Cuda("host graph launch"))?;
            } else {
                b.buffers.forward(model, &b.plan, &mut b.workspace)?;
            }
            stream
                .memcpy_dtoh(&b.buffers.output, &mut b.output)
                .map_err(|_| Error::Cuda("score readback"))
        })?;
        let mut scores = std::mem::take(&mut batch.output);
        if scores.iter().any(|x| !x.is_finite()) {
            return Err(Error::Output);
        }
        for row in scores.chunks_exact_mut(c.actions + c.values) {
            for v in row.iter_mut().skip(c.actions) {
                *v = v.tanh();
            }
        }
        batch.warm = true;
        Ok(scores)
    }
}

fn config() -> ResidualConfig {
    ResidualConfig {
        image: [8, 8, 2],
        width: 64,
        blocks: 2,
        actions: 65,
        values: 1,
    }
}
