//! Hand off the existing Burn optimizer state to a recorded group.
//! Use a private metadata template to preserve each ID, path and rank.
//! No optimizer released to a learner ever shares a mutable staging slot.
//! Full slots always use Burn's Adam schema. A vacant slot means no previous step.
use super::fused::Fused;
use crate::Error;
use burn::{
    module::{Module, ModuleMapper, Param, ParamGroup, ParamId},
    optim::{
        AdamState, DynOptimizer, DynState, ModuleOptimizer, Optimizer, OptimizerRecord,
        RecordState, StateSink, StateSource,
    },
    tensor::{Device, Tensor, kind::BridgeTensor},
};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, Weak},
};

const VACANT: &str = "fresh_adam";

#[derive(Clone)]
struct Slot<const D: usize>(Arc<Mutex<Option<AdamState<D>>>>);

impl<const D: usize> Slot<D> {
    fn new(s: Option<AdamState<D>>) -> Self {
        Self(Arc::new(Mutex::new(s)))
    }

    fn read(&self) -> Option<AdamState<D>> {
        // No writer can ever access a published slot. The only mutations
        // are private writes during adoption and construction.
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl<const D: usize> RecordState for Slot<D> {
    fn state_flatten(&self, prefix: &str, out: &mut StateSink) {
        if let Some(st) = self.read() {
            st.state_flatten(prefix, out);
        } else {
            out.push_scalar(prefix, VACANT, true.into());
        }
    }

    fn state_unflatten(prefix: &str, src: &mut StateSource, d: &Device) -> Option<Self> {
        if let Some(marker) = src.take_scalar(prefix, VACANT) {
            return (bool::try_from(marker).ok()? && !src.has_under(&format!("{prefix}.momentum")))
                .then(|| Self::new(None));
        }
        Some(Self::new(Some(AdamState::state_unflatten(prefix, src, d)?)))
    }
}

// No in-place modification in step or to_device. Both may receive shared state.
#[derive(Clone, Default)]
struct Eager(Fused);

impl Optimizer for Eager {
    type State<const D: usize> = Slot<D>;

    fn step<const D: usize>(
        &self,
        lr: f64,
        x: Tensor<D>,
        grad: Tensor<D>,
        old: Option<Slot<D>>,
    ) -> (Tensor<D>, Option<Slot<D>>) {
        let (w, new) = self.0.step(lr, x, grad, old.and_then(|s| s.read()));
        (w, new.map(|s| Slot::new(Some(s))))
    }

    fn to_device<const D: usize>(s: Slot<D>, device: &Device) -> Slot<D> {
        Slot::new(s.read().map(|a| Fused::to_device(a, device)))
    }
}

#[derive(Default)]
struct Observed {
    slots: HashMap<ParamId, DynState>,
    failed: bool,
}

// A fresh collector per private optimizer. Drop it before exposing a clone.
// The adapter's Weak cannot prolong a transaction or observe a different one.
struct Capture(Arc<Mutex<Observed>>, Device);

struct Route {
    inner: Eager,
    id: ParamId,
    rank: usize,
    device: Device,
    capture: Weak<Mutex<Observed>>,
}

impl Route {
    fn observe(&self, state: &DynState) {
        if let Some(capture) = self.capture.upgrade() {
            // The fallible drain will reject a poisoned collector.
            let Ok(mut c) = capture.lock() else {
                return;
            };
            if state.rank() != self.rank || c.slots.insert(self.id, state.clone()).is_some() {
                c.failed = true;
            }
        }
    }
}

impl DynOptimizer for Route {
    fn step_dyn(
        &self,
        rank: usize,
        lr: f64,
        x: BridgeTensor,
        g: BridgeTensor,
        old: Option<DynState>,
    ) -> (BridgeTensor, Option<DynState>) {
        self.inner.step_dyn(rank, lr, x, g, old)
    }

    fn to_device_dyn(&self, s: DynState, device: &Device) -> DynState {
        self.inner.to_device_dyn(s, device)
    }

    fn state_flatten(&self, prefix: &str, state: &DynState, sink: &mut StateSink) {
        self.inner.state_flatten(prefix, state, sink)
    }

    fn state_unflatten(
        &self,
        rank: usize,
        prefix: &str,
        src: &mut StateSource,
        _: &Device,
    ) -> Option<DynState> {
        if rank != self.rank || prefix.parse::<u64>().ok()? != self.id.val() {
            return None;
        }
        let state = self
            .inner
            .state_unflatten(rank, prefix, src, &self.device)?;
        self.observe(&state);
        Some(state)
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Spec {
    id: ParamId,
    shape: Vec<usize>,
}

#[derive(Default)]
struct Layout(Vec<Spec>);

impl ModuleMapper for Layout {
    fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        self.0.push(Spec {
            id: p.id,
            shape: p.val().dims().to_vec(),
        });
        p
    }
}

// Preserve provenance even if two slots have the same rank and shape.
struct Saved<const D: usize> {
    id: ParamId,
    state: AdamState<D>,
}

// These states hold immutable Adam snapshots. They never contain an empty slot.
#[derive(Clone, Default)]
pub(crate) struct Bank {
    order: Vec<Spec>,
    states: HashMap<ParamId, DynState>,
    pub(crate) clock: usize,
}

impl Bank {
    pub(crate) fn get<const D: usize>(&self, p: &Param<Tensor<D>>) -> Option<&AdamState<D>> {
        let entry = self.states.get(&p.id)?;
        if entry.rank() != D {
            return None;
        }
        // Slots in this map are constructed exclusively as Saved<D>.
        let saved = entry.downcast_ref::<Saved<D>>();
        (saved.id == p.id).then_some(&saved.state)
    }

    pub(crate) fn ordered<const D: usize>(
        &self,
        index: usize,
        p: &Param<Tensor<D>>,
    ) -> Option<&AdamState<D>> {
        let spec = self.order.get(index)?;
        if p.id != spec.id || spec.shape.as_slice() != p.lazy_shape().as_slice() {
            return None;
        }
        self.get(p)
    }

    // Only mutate a private bank clone. The old DynState and its tensors stay untouched.
    // Bind checks every moment, ID and clock again before installing the whole set.
    pub(crate) fn replace<const D: usize>(
        &mut self,
        p: &Param<Tensor<D>>,
        state: AdamState<D>,
    ) -> Result<(), Error> {
        self.get(p).ok_or(Error::Dimensions)?;
        self.clock = state.momentum.time;
        self.states
            .insert(p.id, DynState::create(Saved { id: p.id, state }, D));
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Mode<'a> {
    // Only a freshly reconstructed private optimizer, before any publication.
    Separate,
    // Set only slots from the private empty template.
    Install(&'a Bank, usize),
}

struct Walk<'a> {
    device: &'a Device,
    slots: HashMap<ParamId, DynState>,
    mode: Mode<'a>,
    bank: Bank,
    error: Option<Error>,
}

impl Walk<'_> {
    fn slot<const D: usize>(&mut self, p: &Param<Tensor<D>>) -> Result<(), Error> {
        let x = p.val();
        let spec = Spec {
            id: p.id,
            shape: x.dims().to_vec(),
        };
        if !x.is_autodiff() || !x.is_require_grad() {
            return Err(Error::NoGradient);
        }
        let cell = self.slots.remove(&p.id).ok_or(Error::NoGradient)?;
        if cell.rank() != D {
            return Err(Error::Dimensions);
        }
        // Only Eager can populate the private ledger, always as Slot<D>.
        let slot = cell.downcast_ref::<Slot<D>>();
        let mut guard = slot.0.lock().map_err(|_| Error::Output)?;
        let adam = match self.mode {
            Mode::Separate => guard.take().ok_or(Error::Dimensions)?,
            Mode::Install(source, _) => {
                if guard.is_some() {
                    return Err(Error::Dimensions);
                }
                source
                    .ordered(self.bank.order.len(), p)
                    .ok_or(Error::Dimensions)?
                    .clone()
            }
        };
        let a = &adam.momentum;
        let device = x.inner().device();
        // Device equality in Burn ignores the autodiff flag.
        if self.device.is_autodiff() || &device != self.device {
            return Err(Error::Dimensions);
        }
        let valid = |v: &Tensor<D>| {
            !v.is_autodiff()
                && !v.is_require_grad()
                && v.device() == device
                && v.dims().as_slice() == spec.shape.as_slice()
                && v.dtype() == burn::tensor::DType::F32
        };
        if !valid(&a.moment_1)
            || !valid(&a.moment_2)
            || a.max_moment_2.is_some()
            || a.time == 0
            || (self.bank.clock != 0 && self.bank.clock != a.time)
        {
            return Err(Error::Dimensions);
        }
        self.bank.clock = a.time;
        if let Mode::Install(_, fail_after) = self.mode {
            *guard = Some(adam.clone());
            if cfg!(test) && self.bank.order.len() + 1 == fail_after {
                return Err(Error::Output);
            }
        }
        self.bank.order.push(spec);
        let saved = Saved {
            id: p.id,
            state: adam,
        };
        self.bank.states.insert(p.id, DynState::create(saved, D));
        Ok(())
    }
}

impl ModuleMapper for Walk<'_> {
    fn enter_module(&mut self, _: &str, kind: &str) {
        if kind == "Reparameterization" {
            self.error = Some(Error::Dimensions);
        }
    }

    fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if self.error.is_none() {
            self.error = self.slot(&p).err();
        }
        p
    }
}

impl Capture {
    fn drain(&self, model: &impl Module, mode: Mode<'_>) -> Result<Bank, Error> {
        let mut guard = self.0.lock().map_err(|_| Error::Output)?;
        let Observed { slots, failed } = std::mem::take(&mut *guard);
        drop(guard);
        if failed {
            return Err(Error::DuplicateParameter);
        }
        let mut walk = Walk {
            device: &self.1,
            slots,
            mode,
            bank: Bank::default(),
            error: None,
        };
        let _ = model.clone().map(&mut walk);
        if let Some(e) = walk.error {
            return Err(e);
        }
        if walk.bank.order.is_empty() || !walk.slots.is_empty() {
            return Err(Error::Dimensions);
        }
        Ok(walk.bank)
    }
}

#[derive(Clone)]
pub(crate) struct Template {
    empty: ModuleOptimizer,
    order: Vec<Spec>,
    device: Device,
}

fn load(order: &[Spec], device: &Device, record: OptimizerRecord) -> (ModuleOptimizer, Capture) {
    let watch = Capture(Arc::default(), device.clone());
    let mut opt = super::optimizer();
    for field in order {
        let adapter = Route {
            inner: Eager::default(),
            id: field.id,
            rank: field.shape.len(),
            device: device.clone(),
            capture: Arc::downgrade(&watch.0),
        };
        opt = opt.with_group(ParamGroup::from_ids(vec![field.id]), adapter, None);
    }
    (opt.load_record(record), watch)
}

impl Template {
    pub(crate) fn adopt(
        model: &impl Module,
        device: &Device,
        historical: OptimizerRecord,
    ) -> Result<(Self, Bank), Error> {
        crate::_network::check_parameters(model)?;
        let mut layout = Layout::default();
        let _ = model.clone().map(&mut layout);
        let order = layout.0;
        if order.is_empty() || historical.len() != 2 * order.len() {
            return Err(Error::NoGradient);
        }
        let (empty, capture) = load(&order, device, historical);
        let bank = capture.drain(model, Mode::Separate)?;
        if !empty.to_record().is_empty() || bank.order != order {
            return Err(Error::Dimensions);
        }
        Ok((
            Self {
                empty,
                order,
                device: device.clone(),
            },
            bank,
        ))
    }

    pub(crate) fn bind(
        &self,
        model: &impl Module,
        bank: &Bank,
        fail_after: usize,
    ) -> Result<ModuleOptimizer, Error> {
        if self.order != bank.order || self.order.len() != bank.states.len() {
            return Err(Error::Dimensions);
        }
        // Each record is independent and complete. Burn owns IDs, ranks and paths.
        // The private empty optimizer has no tensors, its record has no tensor payload.
        let metadata = self.empty.to_record();
        if !metadata.is_empty() {
            return Err(Error::Dimensions);
        }
        let (new, capture) = load(&self.order, &self.device, metadata);
        let added = capture.drain(model, Mode::Install(bank, fail_after))?;
        if added.clock != bank.clock || added.order != self.order {
            return Err(Error::Dimensions);
        }
        Ok(new)
    }
}
