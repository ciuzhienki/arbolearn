//! Shared scalar reductions for Arbolearn. Callers validate their laws and supply finite operands.
//!
//! This internal workspace library keeps the summation order, the cancellation test, and the exact fallback identical in independent solvers and search.

pub mod binary;
pub mod joint;
pub mod rank;

/// Test whether a sequential sum needs an exact second pass.
#[inline]
pub fn needs_exact(sum: f64, magnitude: f64, width: usize) -> bool {
    // Near the top of the exponent range, round the weighted sum once. The final value can be much smaller than its terms.
    // Use the absolute sum already available from the ordered pass.
    sum.abs() <= magnitude * ((width as f64 + 8.) * f64::EPSILON)
        || sum.abs() < f64::MIN_POSITIVE * 4294967296.
        || magnitude > 1e288
        || !sum.is_finite()
}
