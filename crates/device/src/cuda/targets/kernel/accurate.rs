//! Rare recovery path for the resident policy reductions. All lanes
//! of a row take the same passes. Each lane reads its own original
//! slots and retains only two integer prefixes and one partial digit.

use crate::kernel::{precise, rank};
use cubecl::prelude::*;

#[cube]
pub(super) fn needed(mean: f64, low: f64, high: f64, width: u32) -> bool {
    let peak = f64::max(low.abs(), high.abs());
    low != high && sensitive(mean, peak, width)
}

#[cube]
pub(super) fn sensitive(mean: f64, peak: f64, width: u32) -> bool {
    peak > 1.0e288
        || rank::tiny(peak)
        || rank::tiny(mean.abs())
        || mean.abs() <= peak * ((width as f64 + 32.) * f64::EPSILON)
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(super) struct Sum {
    positive: precise::Prefix,
    negative: precise::Prefix,
    pub bit: u32,
    next: u32,
    digit: i64,
}

#[cube]
pub(super) fn start() -> Sum {
    Sum {
        positive: precise::zero(),
        negative: precise::zero(),
        bit: 0,
        next: precise::END,
        digit: 0,
    }
}

#[cube]
pub(super) fn add(sum: &mut Sum, p: f64, x: f64) {
    let (digit, next) = precise::term(p, x, sum.bit);
    sum.next = sum.next.min(next);
    sum.digit += digit;
}

#[cube]
pub(super) fn advance(sum: &mut Sum) {
    let total = plane_sum(sum.digit);
    let next = plane_min(sum.next);
    precise::push(&mut sum.positive, total, sum.bit, next);
    precise::push(&mut sum.negative, -total, sum.bit, next);
    sum.next = precise::END;
    sum.bit = next;
    sum.digit = 0;
}

#[cube]
pub(super) fn more(sum: Sum) -> bool {
    sum.bit < precise::END
}

#[cube]
pub(super) fn result(sum: Sum) -> f64 {
    precise::result(sum.positive, sum.negative)
}

#[cube]
pub(super) fn ratio(sum: Sum, mass: u64) -> f64 {
    precise::ratio(sum.positive, sum.negative, mass)
}
