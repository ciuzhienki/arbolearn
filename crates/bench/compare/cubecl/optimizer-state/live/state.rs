//! Read live Adam slots in Burn's optimizer order. Never write to a source.
//! Only the caller's known default Fused configuration is eligible.
use super::*;
use crate::_adam::rolling::State;
use burn::optim::{AdamState, AdaptiveMomentumState, ModuleOptimizer};

struct Read<'a> {
    optimizer: &'a ModuleOptimizer,
    slots: State,
    clock: Option<usize>,
    error: Option<Error>,
}

impl Read<'_> {
    fn collect<const D: usize>(&mut self, p: &Param<Tensor<D>>) -> Result<(), Error> {
        let x = p.val();
        if !x.is_autodiff() || !x.is_require_grad() {
            return Err(Error::NoGradient);
        }
        let state: &AdamState<D> = self.optimizer.parameter_state(p).ok_or(Error::Dimensions)?;
        let a = &state.momentum;
        if a.max_moment_2.is_some() || a.time == 0 || self.clock.is_some_and(|t| t != a.time) {
            return Err(Error::Dimensions);
        }
        let w = raw(&x.inner()).ok_or(Error::Dimensions)?;
        if w.meta.shape().as_slice().len() != D || w.shape() != p.lazy_shape() {
            return Err(Error::Dimensions);
        }
        let moment = |t: &Tensor<D>| {
            if t.is_autodiff() || t.is_require_grad() {
                return Err(Error::Dimensions);
            }
            raw(t)
                .filter(|v| v.shape() == w.shape())
                .ok_or(Error::Dimensions)
        };
        let (m, v) = (moment(&a.moment_1)?, moment(&a.moment_2)?);
        self.slots.push([w, m, v]);
        self.clock = Some(a.time);
        Ok(())
    }
}

impl ModuleMapper for Read<'_> {
    fn enter_module(&mut self, _: &str, kind: &str) {
        if kind == "Reparameterization" {
            self.error = Some(Error::Dimensions);
        }
    }

    fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if self.error.is_none() {
            self.error = self.collect(&p).err();
        }
        p
    }
}

fn inspect<M: Snapshot>(model: &M, optimizer: &ModuleOptimizer) -> Result<(State, usize), Error> {
    if optimizer.has_gradient_clipping()
        || burn::backend::distributed::get_distributed_sync_client::<Cuda>().is_some()
    {
        return Err(Error::Cuda(
            "recorded Adam requires unclipped local updates",
        ));
    }
    crate::_network::check_parameters(model)?;
    let mut read = Read {
        optimizer,
        slots: State::new(),
        clock: None,
        error: None,
    };
    let _ = model.clone().map(&mut read);
    if let Some(error) = read.error {
        return Err(error);
    }
    Ok((read.slots, read.clock.ok_or(Error::NoGradient)?))
}

pub(crate) fn import<M: Snapshot>(
    model: &M,
    optimizer: &ModuleOptimizer,
) -> Result<(State, usize), Error> {
    let (slots, clock) = inspect(model, optimizer)?;
    check(&[slots.as_flattened()], true)?;
    Ok((slots, clock))
}

struct Write<'a> {
    optimizer: &'a mut ModuleOptimizer,
    copies: std::vec::IntoIter<[CubeTensor; 3]>,
    clock: usize,
    failed: bool,
}

impl ModuleMapper for Write<'_> {
    fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if self.failed {
            return p;
        }
        let Some([w, m, v]) = self.copies.next() else {
            self.failed = true;
            return p;
        };
        let wrap = |x| Tensor::<D>::from_primitive::<Cuda>(Cuda::import(x));
        let state = AdamState::new(AdaptiveMomentumState::new(self.clock, wrap(m), wrap(v)));
        if self.optimizer.replace_parameter_state(&p, state).is_err() {
            self.failed = true;
            return p;
        }
        // Param::map preserves the ID, load/save mapper and configured training state. Restore the tensor context just as Burn's optimizer does.
        let id = p.id;
        p.map(|old| {
            let mut next = Tensor::from_inner(wrap(w));
            if let Some(strategy) = old.gradient_checkpointing_strategy() {
                next = next.with_gradient_checkpointing_strategy(strategy);
            }
            next = next.require_grad();
            if old.is_distributed() {
                next = next.set_distributed(id);
            }
            next
        })
    }
}

/// The optimizer is a staged copy. The caller must discard it on any error. Outputs must already be detached from the private recording's storage.
pub(crate) fn publish<M: Snapshot>(
    model: &M,
    optimizer: &mut ModuleOptimizer,
    copied: State,
    clock: usize,
) -> Result<M, Error> {
    let (original, previous) = inspect(model, optimizer)?;
    let (src, dst) = (original.as_flattened(), copied.as_flattened());
    if clock < previous
        || src.len() != dst.len()
        || src
            .iter()
            .zip(dst)
            .any(|(x, y)| x.shape() != y.shape() || bytes(y, false).is_none())
    {
        return Err(Error::Dimensions);
    }
    // Pitched sources are allowed. Reject all cross-bank aliases, wrong devices or streams and missing slots before changing the first state.
    check(&[src, dst], true)?;
    let mut write = Write {
        optimizer,
        copies: copied.into_iter(),
        clock,
        failed: false,
    };
    let result = model.clone().map(&mut write);
    if write.failed || write.copies.next().is_some() {
        return Err(Error::Dimensions);
    }
    Ok(result)
}
