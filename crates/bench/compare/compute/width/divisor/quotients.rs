//! Frozen-target priorities for one visit below a halving root.

use crate::{alloc::Touched, root::prior_peak};
use std::sync::atomic::{AtomicU8, Ordering};

static METHOD: AtomicU8 = AtomicU8::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Method {
    Tracking,
    Webster,
    Mode,
}

pub fn select(method: Method) {
    METHOD.store(method as u8, Ordering::Relaxed);
}

pub(crate) fn active() -> Method {
    match METHOD.load(Ordering::Relaxed) {
        0 => Method::Tracking,
        1 => Method::Webster,
        2 => Method::Mode,
        _ => unreachable!(),
    }
}

#[inline]
fn denominator(method: Method, n: u64) -> f64 {
    let n = n as f64;
    match method {
        Method::Webster => 2. * n + 1.,
        Method::Mode => n + 1.,
        Method::Tracking => unreachable!(),
    }
}

// No normalization sum. With the library's shifted factors, f32 priors and
// u64 visits, the cross-products stay finite even at opposite utility limits.
pub fn pick(
    method: Method,
    known: &[Touched<u64>],
    next: Option<(usize, f64)>,
    unseen: f64,
    scale: f64,
) -> Option<usize> {
    let choices = known
        .iter()
        .map(|t| (t.edge, t.prior, t.q, t.count))
        .chain(next.map(|(i, p)| (i, p, unseen, 0)))
        .filter(|&(_, p, _, _)| p > 0.);
    let peak = prior_peak(choices.clone().map(|(_, _, q, _)| q), scale)?;
    let (index, _, _) = choices
        .map(|(i, p, q, n)| (i, p * peak.factor(q, scale), denominator(method, n)))
        .reduce(|a, b| {
            if (a.1 * b.2)
                .total_cmp(&(b.1 * a.2))
                .then(b.0.cmp(&a.0))
                .is_lt()
            {
                b
            } else {
                a
            }
        })?;
    Some(index)
}
