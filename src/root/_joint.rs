//! Compare two policies without rounding away a common continuation.

use crate::utility::{Backup, Continuation};
pub(crate) use arbolearn_numerics::joint::exact_reward;
use arbolearn_numerics::{
    joint::{self, Edge},
    needs_exact,
};

type Outcome = (f64, Backup<f64>, f64);

pub(crate) fn joint_value<I: Iterator<Item = Outcome> + Clone, const DIFFERENCE: bool>(
    rows: impl Iterator<Item = (f64, I)> + Clone,
    (target, baseline): (f64, f64),
) -> Option<f64> {
    let scalar = || {
        rows.clone().map(|(p, outcomes)| {
            (
                p,
                outcomes.map(|(w, edge, next)| {
                    (
                        w,
                        Edge {
                            reward: edge.reward,
                            discount: edge.discount,
                        },
                        next,
                    )
                }),
            )
        })
    };
    if !DIFFERENCE {
        return joint::mean(scalar(), target);
    }
    let mut carried = Continuation::new(0.);
    let mut magnitude = 0.;
    let mut count = 0;
    let mut tiny = false;
    for (raw, outcomes) in rows.clone() {
        let mass = if raw < 0. { baseline } else { target };
        let p = if mass == 1. { raw } else { raw / mass };
        tiny |= mass != 1. && p.abs() < f64::MIN_POSITIVE;
        let mut corrected = Continuation::new(0.);
        let mut size = 0.;
        for (w, edge, next) in outcomes {
            let future = if edge.discount == 0. { 0. } else { next };
            // Preserve the local reward in the presence of a large common continuation.
            let q = Continuation::new(future).prepend(edge);
            corrected = corrected.plus(q.scale(w));
            size += w * (edge.reward.abs() + (edge.discount * future).abs());
            count += 1;
        }
        carried = carried.plus(corrected.scale(p));
        magnitude += p.abs() * size;
    }
    let sum = carried.value();
    if !tiny && !needs_exact(sum, magnitude, count) {
        return sum.is_finite().then_some(sum);
    }
    // A counterfactual branch may overflow. The caller can retry at a smaller scale.
    joint::difference(scalar())
}
