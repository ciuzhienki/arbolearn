//! Move generation for the compiled rollout and batched neural model.

#[cfg(feature = "cuda")]
use cubecl::prelude::*;

// Expand one or more starts in both directions. A capture can have at most six discs between its ends.
#[inline]
#[cfg_attr(feature = "cuda", cube)]
fn runs(start: u64, other: u64, d: u64) -> (u64, u64) {
    let mut left = (start << d) & other;
    let mut right = (start >> d) & other;
    left |= (left << d) & other;
    right |= (right >> d) & other;
    let pair = other & (other << d);
    let back = other & (other >> d);
    let step = 2u64 * d;
    left |= (left << step) & pair;
    right |= (right >> step) & back;
    left |= (left << step) & pair;
    right |= (right >> step) & back;
    (left, right)
}

#[inline]
#[cfg_attr(feature = "cuda", cube)]
fn ends(own: u64, other: u64, d: u64) -> u64 {
    let (left, right) = runs(own, other, d);
    (left << d) | (right >> d)
}

#[inline]
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn moves(own: u64, opp: u64) -> u64 {
    // A captured disc can only be on an outside file for a vertical capture.
    let mid = opp & 0x7e7e_7e7e_7e7e_7e7eu64;
    let mask = ends(own, mid, 1) | ends(own, mid, 7) | ends(own, opp, 8) | ends(own, mid, 9);
    mask & !(own | opp)
}

#[inline]
#[cfg_attr(feature = "cuda", cube)]
fn captured(square: u64, own: u64, other: u64, d: u64) -> u64 {
    let (left, right) = runs(square, other, d);
    let high = if (left << d) & own != 0 { left } else { 0u64 };
    let low = if (right >> d) & own != 0 { right } else { 0u64 };
    high | low
}

#[inline]
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn play(square: u64, own: u64, opp: u64) -> (u64, u64) {
    let mid = opp & 0x7e7e_7e7e_7e7e_7e7eu64;
    let flips = captured(square, own, mid, 1)
        | captured(square, own, mid, 7)
        | captured(square, own, opp, 8)
        | captured(square, own, mid, 9);
    (opp ^ flips, own | square | flips)
}
