//! Private phase schedules for a serial search with up to sixteen candidates.

use std::cell::Cell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Halving,
    Balanced,
    Reciprocal,
}

thread_local! {
    static CURRENT: Cell<Method> = const { Cell::new(Method::Halving) };
}

pub fn select(method: Method) {
    CURRENT.set(method);
}

pub fn phases(k: u32, budget: u32) -> Vec<(usize, u32)> {
    let method = CURRENT.get();
    if method == Method::Halving || k < 2 {
        return crate::alloc::phases(k, budget);
    }
    assert!(k <= 16 && k <= budget);
    // The least common multiple of 1 through 16 clears every denominator after squaring.
    const L: u64 = 720_720;
    let weight = |s: u32| {
        let t = u64::from(s);
        match method {
            Method::Balanced => (L / (t - 1)).pow(2) * t,
            Method::Reciprocal => L / t,
            Method::Halving => unreachable!(),
        }
    };
    let total = weight(2) + (2..=k).map(weight).sum::<u64>();
    let mut schedule = Vec::with_capacity(k as usize);
    let mut used = 0;
    let mut before = 0;
    for s in (2..=k).rev() {
        let quota = if s == 2 {
            before + (budget - used) / 2
        } else {
            // A u32 budget times a squared weight can exceed u64.
            let value = u128::from(budget - k) * u128::from(weight(s)) / u128::from(total);
            1 + u32::try_from(value).expect("a share fits the budget")
        };
        if quota > before {
            used += (quota - before) * s;
            schedule.push((s as usize, quota));
            before = quota;
        }
    }
    if used < budget {
        assert_eq!(used + 1, budget);
        schedule.push((1, before + 1));
    }
    schedule
}
