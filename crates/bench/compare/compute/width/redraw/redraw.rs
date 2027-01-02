//! A single optional redraw from the visit distribution, or a greedy choice.
//! Each worker handles one decision at a time and each tree freezes its method.

use crate::utility::{Player, Utility};
use std::cell::Cell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Mean,
    Redraw,
    Greedy,
}

thread_local! {
    static NEXT: Cell<Method> = const { Cell::new(Method::Mean) };
}

pub fn select(value: Method) {
    NEXT.set(value);
}

pub(crate) fn active() -> Method {
    NEXT.get()
}

// All returns in this panel are bounded. The incoming sum already includes one prediction. The offer and fallback both sample only completed visits.
pub fn adjust<U: Utility>(
    rule: Method,
    actor: Player,
    prediction: U,
    total: u64,
    sum: U,
    rows: impl Iterator<Item = (u64, U)>,
) -> U {
    if rule == Method::Mean || total <= 1 {
        return sum;
    }
    let n = total as f64;
    let center = sum.plus_scaled(prediction, -1.).scaled(1. / n);
    let mut kept = U::zero();
    let mut mass = 0;
    let mut threshold = center.of(actor);
    if rule == Method::Greedy {
        threshold = f64::NEG_INFINITY;
    }
    for (copies, value) in rows {
        let q = value.of(actor);
        if q < threshold {
            continue;
        }
        if rule == Method::Greedy && q > threshold {
            threshold = q;
            kept = U::zero();
            mass = 0;
        }
        kept = kept.plus_scaled(value, copies as f64);
        mass += copies;
    }
    // If a constant falls just below its rounded average, every visit retries.
    if mass == total || mass == 0 {
        return sum;
    }
    if rule == Method::Redraw {
        prediction
            .plus_scaled(kept, 1.)
            .plus_scaled(center, (total - mass) as f64)
    } else {
        prediction.plus_scaled(kept, n / mass as f64)
    }
}
