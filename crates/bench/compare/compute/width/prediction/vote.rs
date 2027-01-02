//! Weight on an interior value prediction in the private, serial study.

use crate::utility::Utility;
use std::cell::Cell;

thread_local! {
    static NEXT: Cell<Method> = const { Cell::new(Method::One) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Method {
    Withdraw = 0,
    One = 1,
    Multiple = 4,
}

pub fn select(method: Method) {
    NEXT.set(method);
}

pub(crate) fn active() -> Method {
    NEXT.get()
}

impl Method {
    pub(crate) fn initial<U: Utility>(self, prediction: U) -> U {
        match self {
            Self::Withdraw => U::zero(),
            Self::One => prediction,
            Self::Multiple => prediction.scaled(4.),
        }
    }

    // The visit ledger still includes one expansion at each decision.
    pub(crate) fn mass(self, count: u64) -> f64 {
        match self {
            Self::One => count.max(1) as f64,
            Self::Withdraw => count.saturating_sub(1).max(1) as f64,
            Self::Multiple => count as f64 + 3.,
        }
    }
}
