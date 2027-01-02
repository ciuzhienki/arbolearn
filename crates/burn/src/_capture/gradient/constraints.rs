use super::{CudaUpdate, PrepareCudaUpdate};
use crate::{Dqn, Error, Mlp, default_device};
use arbolearn::rl::{Discrete, Step, Transition};
use burn::{
    module::{Module, Param, Reparameterization, Reparameterizer},
    tensor::Tensor,
};

// The effective weight differs from its base without changing the number
// or shapes of the trainable parameters that a visitor sees.
#[derive(Debug, Module)]
struct Scale {
    factor: f32,
}

impl Reparameterization for Scale {
    const NAME: &'static str = "scale";

    fn apply<const D: usize>(&self, base: Tensor<D>) -> Tensor<D> {
        base * self.factor
    }
}

impl Reparameterizer for Scale {
    type Reparam = Self;

    fn reparameterize<const D: usize>(
        &mut self,
        _: &str,
        param: Param<Tensor<D>>,
    ) -> (Param<Tensor<D>>, Option<Self>) {
        (param, Some(self.clone()))
    }
}

// Also exercise the visitor convention when eager CUDA is unavailable.
// A Burn upgrade must never silently treat a transform as a plain parameter.
#[test]
fn inspection_checks_the_original_parameterization() -> Result<(), Error> {
    let device = default_device();
    let model = Mlp::new(2, 4, 2, &device, 11)?;
    let scaled = model.clone().apply_reparameterization(Scale { factor: 2. });
    for (network, expected) in [
        (model.clone(), Ok(())),
        (scaled, Err(Error::Dimensions)),
        (model.freeze(), Err(Error::NoGradient)),
    ] {
        let learner = Dqn::new(network, &device, Default::default())?;
        assert_eq!(super::inspect(learner.model(), None), expected);
    }
    Ok(())
}

#[test]
fn reject_transformed_or_frozen_parameters_before_capture_and_replay() -> Result<(), Error> {
    let device = default_device();
    if !crate::_cube::eager_cuda(&device) {
        return Ok(());
    }
    let model = Mlp::new(2, 4, 2, &device, 17)?;
    let mut plain = Dqn::new(model.clone(), &device, Default::default())?;
    let row = Transition {
        observation: Discrete::new([1., 0.], [0, 1]),
        action: 1,
        info: (),
        next: Step::terminal(Discrete::new([0., 0.], []), 1.),
    };
    let batch = plain.prepare_returns(&[&row], &[1.])?;
    let mut graph = plain.prepare_cuda_update(&batch)?;
    let scaled = model.clone().apply_reparameterization(Scale { factor: 2. });
    assert_ne!(scaled.export()?, model.export()?);
    for (network, error) in [
        (scaled, Error::Dimensions),
        (model.freeze(), Error::NoGradient),
    ] {
        let mut other = Dqn::new(network, &device, plain.config())?;
        let before = other.model().export()?;
        assert!(matches!(other.prepare_cuda_update(&batch), Err(e) if e == error));
        assert_eq!(graph.update(&mut other, &batch, 0.001), Err(error));
        assert_eq!(other.updates(), 0);
        assert_eq!(other.model().export()?, before);
        assert_eq!(other.target().export()?, before);
    }
    assert_eq!(graph.update(&mut plain, &batch, 0.001)?.step, 1);
    Ok(())
}

#[test]
fn collecting_old_parameter_roots_keeps_other_tapes_live() -> Result<(), Error> {
    let device = default_device().autodiff();
    let x = Tensor::<1>::from_data([3.], &device).require_grad();
    let square = x.clone() * x.clone();
    let mut roots = super::PendingRoots::default();
    assert!(roots.account(super::ROOT_INTERVAL - 1, &square)?.is_none());
    assert_eq!(roots.0, super::ROOT_INTERVAL - 1);
    for count in [1, super::ROOT_INTERVAL + 1] {
        let seed = roots.account(count, &square)?.ok_or(Error::NoGradient)?;
        assert_eq!(crate::_network::read(seed)?, [1.]);
        assert_eq!(roots.0, 0);
    }
    let gradient = x.grad(&square.backward()).ok_or(Error::NoGradient)?;
    assert_eq!(crate::_network::read(gradient)?, [6.]);
    Ok(())
}
