//! State arithmetic is independent of the statistics in the tree.
//! Only the built-in latent model has a projection cache, in f64.
//! Keep the custom-model path free of type punning or widening casts.

use super::Request;
#[cfg(feature = "cuda")]
use cubecl::prelude::*;
#[cfg(not(feature = "cuda"))]
pub(crate) use host::Numeric;

#[cfg(not(feature = "cuda"))]
mod host {
    pub trait Numeric: Copy + Send + Sync + PartialOrd + 'static {
        fn min_value() -> Self;
        fn max_value() -> Self;
        fn from_int(n: i64) -> Self;
    }

    macro_rules! scalar {
        ($($t:ty),+) => {$(
            impl Numeric for $t {
                fn min_value() -> Self { Self::MIN }
                fn max_value() -> Self { Self::MAX }
                fn from_int(n: i64) -> Self { n as Self }
            }
        )+};
    }
    scalar!(f32, f64, u8, u16, u32, u64, i8, i16, i32, i64);
}

/// A native scalar stored in a recurrent state or its parameters.
/// Supports `f32`, `f64`, and signed or unsigned integers up to 64 bits.
#[allow(
    private_bounds,
    reason = "only native state representations have kernels"
)]
pub trait StateScalar: Numeric + Storage {}

pub(crate) trait Storage: Numeric {
    type Cache: Projection<Self>;
    fn projected(_data: &[Self]) -> Result<&[f64], crate::Error> {
        Err(crate::Error::Config)
    }
}

macro_rules! native {
    ($($t:ty),+) => {$(
        impl StateScalar for $t {}
        impl Storage for $t {
            type Cache = Uncached;
        }
    )+};
}
native!(f32, u8, u16, u32, u64, i8, i16, i32, i64);

impl StateScalar for f64 {}
impl Storage for f64 {
    type Cache = crate::nn::Latent;
    fn projected(data: &[Self]) -> Result<&[f64], crate::Error> {
        Ok(data)
    }
}

#[cfg_attr(feature = "cuda", cube)]
pub(crate) trait Projection<S: Numeric>: Send + Sync + 'static {
    fn project(weights: &[S], parent: &[S], output: &mut [S], actions: usize);
    #[allow(
        clippy::too_many_arguments,
        reason = "same output slices as TypedDynamics with a horizon mask"
    )]
    fn predict(
        request: Request,
        weights: &[S],
        parent: &[S],
        child: &mut [S],
        reward: &mut [f64],
        value: &mut [f64],
        prior: &mut [f64],
        pruned: bool,
    ) -> (usize, f64);
}

pub(crate) struct Uncached;

#[cfg_attr(feature = "cuda", cube)]
impl<S: Numeric> Projection<S> for Uncached {
    fn project(_weights: &[S], _parent: &[S], _output: &mut [S], _actions: usize) {}

    // Only the validated latent constructor can set a nonzero cache
    // limit. Fail transition validation if this invariant ever breaks.
    fn predict(
        _request: Request,
        _weights: &[S],
        _parent: &[S],
        _child: &mut [S],
        _reward: &mut [f64],
        _value: &mut [f64],
        _prior: &mut [f64],
        _pruned: bool,
    ) -> (usize, f64) {
        (0usize, -1.0)
    }
}

#[cfg_attr(feature = "cuda", cube)]
impl Projection<f64> for crate::nn::Latent {
    fn project(weights: &[f64], parent: &[f64], output: &mut [f64], actions: usize) {
        crate::nn::_latent::project(weights, parent, output, actions);
    }

    fn predict(
        request: Request,
        weights: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        prior: &mut [f64],
        pruned: bool,
    ) -> (usize, f64) {
        crate::nn::_latent::predict(
            request, weights, parent, child, reward, value, prior, true, pruned,
        )
    }
}
