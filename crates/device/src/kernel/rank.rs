//! Shared floating-point policy operations for tree decisions and CUDA root reductions.

#[cfg(feature = "cuda")]
use cubecl::prelude::*;

// CPU paths also run in CUDA builds. Use the native casts there and use CubeCL to reinterpret bits only inside kernels.
fn bits(x: f64) -> u64 {
    x.to_bits()
}
fn number(x: u64) -> f64 {
    f64::from_bits(x)
}

#[cfg(feature = "cuda")]
mod bits {
    use cubecl::prelude::*;
    #[cube]
    pub(super) fn cast(x: f64) -> u64 {
        u64::reinterpret(x)
    }
    pub(super) use cast::expand;
}
#[cfg(feature = "cuda")]
mod number {
    use cubecl::prelude::*;
    #[cube]
    pub(super) fn cast(x: u64) -> f64 {
        f64::reinterpret(x)
    }
    pub(super) use cast::expand;
}

// Sort IEEE numbers using unsigned comparisons. Compare actual values for ties, including signed zeros.
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn key(x: f64) -> u64 {
    let word = bits(x);
    let sign = 1u64 << 63u32;
    if word >= sign { !word } else { word ^ sign }
}

#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn score(key: u64) -> f64 {
    let sign = 1u64 << 63u32;
    let word = if key >= sign { key ^ sign } else { !key };
    number(word)
}

#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn boltzmann(x: f64, best: f64, temperature: f64) -> f64 {
    boltzmann_scaled(x, best, temperature, 0.)
}

// All paths share the exponential. Divide the two terms separately
// only when subtracting opposite extremes overflows. The optional
// reciprocal must be supplied by exact_inverse.
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn boltzmann_scaled(x: f64, best: f64, temperature: f64, inverse: f64) -> f64 {
    let gap = x - best;
    let scaled = if gap < -f64::MAX {
        x / temperature - best / temperature
    } else if inverse > 0. {
        gap * inverse
    } else {
        gap / temperature
    };
    scaled.exp()
}

pub(crate) use super::steps::tiny;

// Match the high end of the scalar policy reduction. A fast path
// can also pass a conservative bound on the absolute sum.
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn extreme(magnitude: f64) -> bool {
    magnitude > 1.0e288
}

// A positive temperature with no fraction bits is a power of two.
// Multiplication by its exact normal reciprocal rounds like division.
// Keep division when either operand could be flushed to zero.
#[inline]
pub(crate) fn exact_inverse(t: f64) -> Option<f64> {
    if t.to_bits().trailing_zeros() < f64::MANTISSA_DIGITS - 1 {
        return None;
    }
    let inverse = t.recip();
    inverse.is_normal().then_some(inverse)
}
