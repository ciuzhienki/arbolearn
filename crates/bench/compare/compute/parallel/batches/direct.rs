//! Solve the inventory model directly with exact integer returns.
use crate::model::{Model, Store, Variant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scan {
    Full,
    Breakpoints,
}

#[derive(Debug)]
pub struct Direct {
    pub values: Vec<i64>,
    pub slots: Vec<usize>,
    pub actions: usize,
    pub branches: usize,
}

pub fn denominator(model: &Model, remaining: usize) -> i64 {
    (16 * model.capacity as i64) << (5 * remaining - 3)
}

// A one-day reward has units of 1/(16 C). The branch mass has units of 1/4.
// Before the last day, the next denominator is smaller by a factor of 32.
fn score(model: &Model, values: &[i64], depth: usize, store: &Store, y: usize) -> i64 {
    let days = model.spec.horizon - depth;
    let mut total = 0;
    for event in store.branches() {
        let d = event.amount as i64;
        let sold = (y as i64).min(d);
        let buy = (y - store.stock) as i64;
        let left = y as i64 - sold;
        let gain = (store.price + 2) * sold - store.cost * buy - left - 2 * d;
        let future = if days > 1 {
            let next = model.lookup[depth + 1][8 * event.regime + (left as usize / model.unit)];
            values[next] * 7
        } else {
            0
        };
        total += event.mass * ((gain << (5 * (days - 1))) + future);
    }
    total
}

// Only inventory bin boundaries can change a continuation score.
// Between boundaries and demand points the immediate reward is affine.
fn points(model: &Model, store: &Store) -> [u64; 5] {
    let mut bits = [0u64; 5];
    let mut add = |y: usize| bits[y / 64] |= 1 << (y % 64);
    add(0);
    add(model.capacity);
    for event in store.branches() {
        add(event.amount);
        if model.spec.horizon > 1 {
            for bin in 1..8 {
                let boundary = event.amount + bin * model.unit;
                if boundary > model.capacity {
                    break;
                }
                add(boundary - 1);
                add(boundary);
            }
        }
    }
    bits
}

impl Direct {
    pub fn new(model: &Model) -> Self {
        let n = model.stores.len();
        Self {
            values: vec![0; n],
            slots: vec![0; n],
            actions: 0,
            branches: 0,
        }
    }

    pub fn solve(&mut self, model: &Model, scan: Scan) {
        self.actions = 0;
        self.branches = 0;
        let reversed = model.spec.variant == Variant::Mirror;
        for (depth, pair) in model.levels.windows(2).enumerate().rev() {
            for i in pair[0]..pair[1] {
                let store = &model.stores[i];
                let mut best = i64::MIN;
                let mut slot = usize::MAX;
                let mut count = 0;
                let mut consider = |k: usize, y: usize| {
                    let value = score(model, &self.values, depth, store, y);
                    if value > best || (value == best && k < slot) {
                        best = value;
                        slot = k;
                    }
                    count += 1;
                };
                if scan == Scan::Breakpoints && depth == 0 {
                    for (offset, mut mask) in points(model, store).into_iter().enumerate() {
                        while mask != 0 {
                            let y = 64 * offset + mask.trailing_zeros() as usize;
                            let k = if reversed { model.capacity - y } else { y };
                            consider(k, y);
                            mask &= mask - 1;
                        }
                    }
                } else {
                    let step = if depth == 0 { 1 } else { model.unit };
                    let n = (model.capacity - store.stock) / step + 1;
                    for k in 0..n {
                        let amount = if reversed {
                            model.capacity - k * step
                        } else {
                            store.stock + k * step
                        };
                        consider(k, amount);
                    }
                }
                self.actions += count;
                self.branches += count * store.branches().len();
                self.values[i] = best;
                self.slots[i] = slot;
            }
        }
    }

    pub fn action_q(&self, model: &Model, depth: usize, state: usize, slot: usize) -> i64 {
        assert!((model.levels[depth]..model.levels[depth + 1]).contains(&state));
        let store = &model.stores[state];
        let step = if depth == 0 { 1 } else { model.unit };
        assert!(slot <= (model.capacity - store.stock) / step);
        let y = if model.spec.variant == Variant::Mirror {
            model.capacity - slot * step
        } else {
            store.stock + slot * step
        };
        score(model, &self.values, depth, store, y)
    }
}
