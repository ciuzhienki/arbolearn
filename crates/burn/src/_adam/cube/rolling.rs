//! Reuse the grouped update with device-resident per-step controls.
use super::*;
use crate::{_adam::check::cuda::Report, Error};
use burn::optim::ModuleOptimizer;
use std::sync::{Arc, Mutex};

pub(crate) type State = Vec<[CubeTensor; 3]>;

pub(crate) struct Flow {
    pending: Arc<Mutex<Vec<Job>>>,
    pub(crate) state: State,
    target: Option<Vec<CubeTensor>>,
    schedule: CubeTensor,
    row: u32,
}

impl Flow {
    pub(crate) fn new(
        state: &State,
        target: Option<&[CubeTensor]>,
        schedule: &CubeTensor,
    ) -> Result<(Self, ModuleOptimizer), Error> {
        if state.is_empty()
            || target.is_some_and(|slots| state.len() != slots.len())
            || !matches!(schedule.meta.shape().as_slice(), [rows, 4] if *rows > 0 && *rows <= u32::MAX as usize / 16)
            || schedule.dtype != DType::F32
        {
            return Err(Error::Dimensions);
        }
        let (queue, pending) = Queue::deferred(true);
        let mut opt = crate::_adam::fused::Fused::default();
        opt.1 = queue;
        Ok((
            Self {
                pending,
                state: state.clone(),
                target: target.map(<[_]>::to_vec),
                schedule: schedule.clone(),
                row: 0,
            },
            opt.into(),
        ))
    }

    // Fail closed on fallback, parameter reorder, missing gradient, or divergent optimizer history.
    pub(crate) fn commit(&mut self, report: Report) -> Result<(), Error> {
        if report.row != self.row
            || [&report.source, &report.output].iter().any(|v| {
                v.handle.service != self.schedule.handle.service
                    || v.device != self.schedule.device
                    || v.handle.stream != self.schedule.handle.stream
            })
        {
            return Err(Error::Dimensions);
        }
        let mut jobs = self.pending.lock().map_err(|_| Error::Output)?;
        if self.row as usize >= self.schedule.shape().num_elements() / 4 {
            return Err(Error::Dimensions);
        }
        if jobs.len() != self.state.len() {
            return Err(Error::Cuda("deferred optimizer omitted a parameter"));
        }
        let id = |x: &CubeTensor| x.handle.memory.clone().binding().id();
        for (i, (job, [x, m, v])) in jobs.iter().zip(&self.state).enumerate() {
            let target = self.target.as_ref().and_then(|slots| slots.get(i));
            let [w, grad, mm, vv] = &job.reads;
            if id(x) != id(w)
                || job.fresh != (self.row == 0)
                || (!job.fresh && (id(mm) != id(m) || id(vv) != id(v)))
                || [w, m, v, grad]
                    .into_iter()
                    .chain(target)
                    .chain(&job.writes)
                    .any(|dst| {
                        dst.shape() != x.shape()
                            || dst.handle.service != self.schedule.handle.service
                            || dst.device != self.schedule.device
                            || dst.handle.stream != self.schedule.handle.stream
                    })
            {
                return Err(Error::Cuda("unexpected parameter or moment identity"));
            }
        }
        // A recording starts with a fresh Burn optimizer, but its first
        // step reads the live entry slots. Later steps consume exactly
        // the moments that Burn recorded in its AdamState.
        for (job, state) in jobs.iter_mut().zip(&mut self.state) {
            let [_, _, m, v] = &mut job.reads;
            let [_, first, second] = state;
            *m = first.clone();
            *v = second.clone();
            *state = job.writes.clone();
        }
        // All identities have passed. Launch disjoint chunks of one
        // optimizer step and advance its shared clock only after the last.
        let mut jobs = jobs.drain(..);
        for (i, chunk) in self.state.chunks(MAX_GROUP).enumerate() {
            let start = i * MAX_GROUP;
            let target = match &self.target {
                Some(slots) => slots
                    .get(start..start + chunk.len())
                    .ok_or(Error::Dimensions)?,
                None => &[][..],
            };
            launch_group(
                jobs.by_ref().take(chunk.len()),
                Some(Schedule {
                    controls: &self.schedule,
                    source: &report.source,
                    output: &report.output,
                    row: self.row,
                    target,
                }),
            );
        }
        self.row += 1;
        Ok(())
    }
}
