//! Resolve a sign that the fast interval check could not settle.
//! For each slot compare the exact integers q_i P and p_i Q,
//! with P and Q the two row masses. The sign selects the endpoint.

use super::Bounds;
use crate::root::_binary::{add, parts, subtract};
use std::cmp::Ordering;

// A probability takes 1075 bits in units of 2^-1074. Allow up to
// 64 extra bits for each sum, even without using the mass check.
// The other factors are a second probability and a finite value
// of at most 2098 bits. Both sums fit in 4376 bits.
type Mass = [u64; 18];
type Product = [u64; 35];
type Total = [u64; 69];

fn mass(row: &[f64]) -> Mass {
    let mut out = [0; 18];
    for &v in row {
        let (word, shift) = parts(v);
        add(&mut out, word, shift);
    }
    out
}

fn accumulate(dst: &mut [u64], source: &[u64], value: f64) {
    if value == 0. {
        return;
    }
    let (factor, shift) = parts(value);
    let mut carry = 0_u128;
    for (index, &word) in source.iter().enumerate() {
        if word == 0 && carry == 0 {
            continue;
        }
        carry += u128::from(word) * u128::from(factor);
        add(dst, carry as u64, shift + 64 * index);
        carry >>= 64;
    }
    add(dst, carry as u64, shift + 64 * source.len());
}

pub(super) fn accepts(baseline: &[f64], proposal: &[f64], bounds: &[Bounds]) -> bool {
    let (p_total, q_total) = (mass(baseline), mass(proposal));
    let mut positive: Total = [0; 69];
    let mut negative: Total = [0; 69];
    for ((&p, &q), &(l, h)) in baseline.iter().zip(proposal).zip(bounds) {
        if p == 0. && q == 0. {
            continue;
        }
        let mut left: Product = [0; 35];
        let mut right: Product = [0; 35];
        accumulate(&mut left, &p_total, q);
        accumulate(&mut right, &q_total, p);
        let (large, small, endpoint, loss) = match left.iter().rev().cmp(right.iter().rev()) {
            Ordering::Equal => continue,
            Ordering::Greater => (&mut left, &right, l, l < 0.),
            Ordering::Less => (&mut right, &left, h, h > 0.),
        };
        subtract(large, small);
        accumulate(
            if loss { &mut negative } else { &mut positive },
            large,
            endpoint,
        );
    }
    positive.iter().rev().cmp(negative.iter().rev()) != Ordering::Less
}
