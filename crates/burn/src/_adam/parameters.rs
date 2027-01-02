//! Verify the *updated* parameters before committing a risky Adam step.
//! A finite loss and gradient do not prove the addition to the old weight fits.
use crate::Error;
use burn::module::{Module, ModuleVisitor, Param};
use burn::tensor::{Bool, Tensor};

/// A bound for this optimizer, with finite f32 weights, default moments
/// from a trusted run and no weight decay. The gradient guard requires
/// |g| < 2^64. Starting from zero, the exponential average then has
/// |m| < 2^65, including rounding. The bias multiplier is below 16 and
/// even the scaled epsilon exceeds 2^-22. Thus the normalized update
/// is below 2^91. A rate at most 2^10 leaves at least two bits of margin
/// before the half-ULP (2^103) needed to overflow at f32::MAX.
/// Larger rates are legal. Validate the result there and for other dtypes.
pub(crate) fn needs_check(rate: f64, mixed: bool) -> bool {
    const {
        assert!(super::BETA1 == 0.9 && super::BETA2 == 0.999 && super::EPSILON == 1e-5);
    }
    mixed || rate > 1024.
}

// CUDA can reject a parameter write independently of the loss. Eager
// CubeCL propagates kernel errors to destination handles. On a lazy or
// opaque backend, evaluate the outputs through the normal Burn reduction.
#[inline]
pub(crate) fn asynchronous(_device: &crate::Device) -> bool {
    #[cfg(feature = "cuda")]
    return matches!(
        _device.as_dispatch(),
        burn::backend::DispatchDevice::Cube(_)
    );
    #[cfg(not(feature = "cuda"))]
    false
}

pub(crate) fn verify(model: &impl Module, numerics: bool) -> Result<(), Error> {
    #[cfg(feature = "cube-adam")]
    if !numerics && let Some(result) = writes::check(model) {
        return result;
    }
    #[cfg(not(feature = "cube-adam"))]
    let _ = numerics;
    validate(model)
}

#[cfg(feature = "cube-adam")]
mod writes;

#[derive(Default)]
struct Finite<const ALL: bool>(Option<Tensor<1, Bool>>);

impl<const ALL: bool> ModuleVisitor for Finite<ALL> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if !ALL && !param.is_require_grad() {
            return;
        }
        let t = param.val().without_autodiff();
        if t.shape().num_elements() == 0 {
            return;
        }
        let ok = t.is_finite().all();
        self.0 = Some(match self.0.take() {
            Some(prev) => {
                let ok = ok.to_device(&prev.device());
                prev.bool_and(ok)
            }
            None => ok,
        });
    }
}

fn finite<const ALL: bool>(model: &impl Module) -> Option<Tensor<1, Bool>> {
    let mut status = Finite::<ALL>::default();
    model.visit(&mut status);
    status.0
}

#[cold]
pub(crate) fn validate(model: &impl Module) -> Result<(), Error> {
    check(finite::<false>(model))
}

// On creation and restore check every floating-point parameter once,
// including weights that never participate in gradient updates.
pub(crate) fn validate_all(model: &impl Module) -> Result<(), Error> {
    check(finite::<true>(model))
}

fn check(status: Option<Tensor<1, Bool>>) -> Result<(), Error> {
    if let Some(ok) = status
        && !ok.try_into_scalar::<bool>().map_err(|_| Error::Output)?
    {
        return Err(Error::NonFiniteLoss);
    }
    Ok(())
}

// No host synchronization is allowed inside capture. Restore the flag
// from the recorded reductions on every replay, including the final step.
#[cfg(feature = "profile-graph")]
pub(crate) fn checked_report(model: &impl Module, losses: Tensor<1>) -> Tensor<1> {
    match finite::<false>(model) {
        None => losses,
        Some(ok) => {
            let failed = ok.bool_not().to_device(&losses.device());
            losses.mask_fill(failed, f32::NAN)
        }
    }
}
