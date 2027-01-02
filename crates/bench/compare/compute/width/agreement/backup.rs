//! Private, serial intervention at the value cache of an internal decision.
use crate::{
    root::{combine, conditional_mean, finite, with_prediction},
    utility::{Player, Utility},
};
use std::sync::atomic::{AtomicU8, Ordering};

// Every measured process handles one decision at a time.
static MODE: AtomicU8 = AtomicU8::new(0);

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    Mean,
    Pair,
    Middle,
    Mix,
}

pub fn select(rule: Rule) {
    MODE.store(rule as u8, Ordering::Relaxed);
}

pub(crate) fn active() -> Rule {
    match MODE.load(Ordering::Relaxed) {
        0 => Rule::Mean,
        1 => Rule::Pair,
        2 => Rule::Middle,
        3 => Rule::Mix,
        _ => unreachable!(),
    }
}

fn weight(rule: Rule, count: u64) -> f64 {
    let n = count as f64;
    match rule {
        Rule::Middle => n * n.sqrt(),
        Rule::Pair => n * n,
        _ => n,
    }
}

// None selects the original summation, including all one-child decisions.
// Entries have positive *local* counts and already include transition rewards.
pub fn alternative<U: Utility>(
    rule: Rule,
    prediction: U,
    actor: Player,
    total: u64,
    rows: impl Iterator<Item = (u64, U)> + Clone,
) -> Option<U> {
    debug_assert_eq!(total, rows.clone().map(|(n, _)| n).sum::<u64>());
    debug_assert!(rows.clone().all(|(n, q)| n > 0 && finite(q)));
    if total < 2 || rule == Rule::Mean {
        return None;
    }
    let (first, _) = rows.clone().next()?;
    if first == total {
        return None;
    }
    let mut mass = 0.;
    let mut sum = U::zero();
    let mut equal = true;
    let mut best = f64::NEG_INFINITY;
    for (n, q) in rows.clone() {
        equal &= n == first;
        let w = weight(rule, n);
        sum = sum.plus_scaled(q, w);
        mass += w;
        if rule == Rule::Mix {
            best = best.max(q.of(actor));
        }
    }
    if equal && rule != Rule::Mix {
        return None;
    }
    let mean = if finite(sum) {
        sum.scaled(1. / mass)
    } else {
        conditional_mean(rows.clone().map(|(n, q)| (weight(rule, n), q)))?
    };
    let continuation = if rule == Rule::Mix {
        let winners = rows
            .filter(|(_, q)| q.of(actor) == best)
            .map(|(_, q)| (1., q));
        combine(mean, 1., conditional_mean(winners)?, 1.)
    } else {
        mean
    };
    Some(with_prediction(prediction, continuation, total))
}
