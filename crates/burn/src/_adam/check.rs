//! A Huber value and its gradient can both be finite while the square
//! consumed by Adam overflows. Test the *reduced* gradients and carry the
//! result in the existing loss read, even inside a recorded transaction.
use crate::Error;
use burn::{
    backend::DType,
    module::{Module, ModuleVisitor, Param},
    optim::GradientsParams,
    tensor::{Bool, Gradients, Tensor},
};

// 2^64 is the first positive f32 whose square exceeds f32::MAX.
pub(super) const LIMIT: f32 = f32::from_bits((127 + 64) << 23);

#[cfg(feature = "cube-adam")]
pub(super) mod cuda;

struct Check {
    host_ok: bool,
    mixed: bool,
    device_ok: Option<Tensor<1, Bool>>,
    #[cfg(feature = "cube-adam")]
    cuda: Option<cuda::Group>,
}

impl Check {
    fn new(_loss: &Tensor<1>) -> Self {
        Self {
            host_ok: true,
            mixed: false,
            device_ok: None,
            #[cfg(feature = "cube-adam")]
            cuda: cuda::Group::new(_loss),
        }
    }

    fn add<const D: usize>(&mut self, g: &Tensor<D>) {
        self.mixed |= g.dtype() != DType::F32;
        if g.shape().num_elements() == 0 {
            return;
        }
        #[cfg(feature = "cpu-fast")]
        if g.dtype() == DType::F32
            && g.device() == crate::Device::flex()
            && let Ok(raw) = g.clone().try_into_primitive::<burn::backend::Flex>()
        {
            let packed;
            let view = match raw.as_slice::<f32>() {
                Some(values) => values,
                None => {
                    packed = raw.to_contiguous();
                    packed.storage::<f32>()
                }
            };
            self.host_ok &= view.iter().fold(true, |ok, x| ok & (x.abs() < LIMIT));
            return;
        }
        #[cfg(feature = "cube-adam")]
        if let Some(group) = &mut self.cuda
            && group.push(g)
        {
            return;
        }
        let ok = if g.dtype() == DType::F32 {
            // One ordered comparison also rejects +/- infinity and NaN.
            g.clone().abs().lower_elem(LIMIT).all()
        } else {
            g.clone().square().is_finite().all()
        };
        self.device_ok = Some(match self.device_ok.take() {
            None => ok,
            Some(previous) => {
                let ok = ok.to_device(&previous.device());
                previous.bool_and(ok)
            }
        });
    }

    fn validated(self) -> Result<Self, Error> {
        if self.host_ok {
            Ok(self)
        } else {
            Err(Error::NonFiniteLoss)
        }
    }

    fn finish(self, loss: Tensor<1>) -> Tensor<1> {
        #[cfg(feature = "cube-adam")]
        let loss = self.cuda.map_or(loss, cuda::Group::finish);
        match self.device_ok {
            Some(ok) => {
                let ok = ok.to_device(&loss.device());
                loss.mask_fill(ok.bool_not(), f32::NAN)
            }
            None => loss,
        }
    }
}

// Replicas may have large local gradients that cancel. Check only the
// reduced map, after Burn has moved every contribution to the primary.
struct Reduced<'a> {
    gradients: &'a GradientsParams,
    check: Check,
}

impl ModuleVisitor for Reduced<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(g) = self.gradients.get::<D>(param.id) {
            self.check.mixed |= param.val().dtype() != DType::F32;
            self.check.add(&g);
        }
    }
}

// A tracked loss may depend only on a fresh input leaf. Adam must see
// at least one model gradient. A connected zero still carries momentum.
pub(crate) fn require_model_gradient(gradients: &GradientsParams) -> Result<(), Error> {
    if gradients.is_empty() {
        return Err(Error::NoGradient);
    }
    Ok(())
}

fn inspect(
    model: &impl Module,
    gradients: &GradientsParams,
    loss: &Tensor<1>,
) -> Result<Check, Error> {
    let mut reduced = Reduced {
        gradients,
        check: Check::new(loss),
    };
    model.visit(&mut reduced);
    reduced.check.validated()
}

// On one device the gradient removed from the tape is already final.
// Match Burn's GradientsParamsConverter and validate it before registration,
// avoiding a second module traversal and a lookup for every parameter.
struct Extract {
    tape: Gradients,
    gradients: GradientsParams,
    count: usize,
    check: Check,
}

impl ModuleVisitor for Extract {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if param.is_require_grad()
            && let t = param.val()
            && let Some(g) = t.grad_remove(&mut self.tape)
        {
            self.check.mixed |= t.dtype() != DType::F32;
            self.check.add(&g);
            self.gradients.register(param.id, g);
            self.count += 1;
        }
    }
}

fn extract(
    model: &impl Module,
    loss: Tensor<1>,
) -> Result<(Tensor<1>, GradientsParams, Check), Error> {
    if !loss.is_tracked() {
        return Err(Error::NoGradient);
    }
    let tape = loss.backward();
    let loss = loss.without_autodiff();
    let mut pass = Extract {
        tape,
        gradients: GradientsParams::new(),
        count: 0,
        check: Check::new(&loss),
    };
    model.visit(&mut pass);
    require_model_gradient(&pass.gradients)?;
    // Ordinary learners reject duplicate identifiers at construction.
    // If an unusual module replaced an entry, inspect the surviving map.
    let check = if pass.count == pass.gradients.len() {
        pass.check.validated()?
    } else {
        inspect(model, &pass.gradients, &loss)?
    };
    Ok((loss, pass.gradients, check))
}

pub(crate) fn backward(
    model: &impl Module,
    loss: Tensor<1>,
) -> Result<(Tensor<1>, GradientsParams, bool), Error> {
    let (loss, gradients, check) = extract(model, loss)?;
    let mixed = check.mixed;
    Ok((check.finish(loss), gradients, mixed))
}

pub(crate) fn checked_loss(
    model: &impl Module,
    gradients: &GradientsParams,
    loss: Tensor<1>,
) -> Result<(Tensor<1>, bool), Error> {
    require_model_gradient(gradients)?;
    let check = inspect(model, gradients, &loss)?;
    let mixed = check.mixed;
    Ok((check.finish(loss), mixed))
}

/// Detached losses in update order. A CUDA prefix can share one destination
/// for all its gradient checks. After a fallback keep using scalar checks.
/// Graph callers must create and fill this inside the same recording.
/// Replay needs the initial zero fill as well as every writer.
pub(crate) struct Losses {
    scalars: Vec<Tensor<1>>,
    #[cfg(feature = "cube-adam")]
    packed: cuda::Packed,
}

impl Losses {
    pub(crate) fn new(steps: usize) -> Self {
        Self {
            scalars: Vec::with_capacity(steps),
            #[cfg(feature = "cube-adam")]
            packed: cuda::Packed::new(steps),
        }
    }

    pub(crate) fn backward(
        &mut self,
        model: &impl Module,
        loss: Tensor<1>,
    ) -> Result<(GradientsParams, bool), Error> {
        let (loss, gradients, check) = extract(model, loss)?;
        let mixed = check.mixed;
        self.push(loss, check)?;
        Ok((gradients, mixed))
    }

    // A rolling fit requires one job per trainable f32 parameter.
    // Its optimizer checks those same reduced gradients as it reads them.
    #[cfg(feature = "profile-rolling")]
    pub(crate) fn scheduled(
        &mut self,
        model: &impl Module,
        loss: Tensor<1>,
    ) -> Result<(GradientsParams, cuda::Report), Error> {
        let (loss, gradients, check) = extract(model, loss)?;
        if loss.dims() != [1]
            || check.mixed
            || check.device_ok.is_some()
            || !self.scalars.is_empty()
        {
            return Err(Error::Output);
        }
        let group = check.cuda.ok_or(Error::Dimensions)?;
        let report = self.packed.scheduled(group, gradients.len())?;
        Ok((gradients, report))
    }

    fn push(&mut self, loss: Tensor<1>, check: Check) -> Result<(), Error> {
        if loss.dims() != [1] {
            return Err(Error::Output);
        }
        #[cfg(feature = "cube-adam")]
        if self.scalars.is_empty()
            && check.device_ok.is_none()
            && let Some(group) = &check.cuda
            && self.packed.push(group)
        {
            return Ok(());
        }
        self.scalars.push(check.finish(loss));
        Ok(())
    }

    pub(crate) fn into_tensors(self) -> Vec<Tensor<1>> {
        #[cfg(feature = "cube-adam")]
        if let Some(vector) = self.packed.finish() {
            let mut losses = self.scalars;
            losses.insert(0, vector);
            return losses;
        }
        self.scalars
    }
}

#[cfg(test)]
mod tests;
