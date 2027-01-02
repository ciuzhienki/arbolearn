//! The first winner's mass conditional on the endpoint lists and fixed replies.

use crate::sampler::Plan;

#[cfg(test)]
#[path = "behavior/tests.rs"]
mod tests;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Edge {
    Single,
    First,
    Last,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Ticket<A> {
    action: A,
    prior: u64,
    accept: u64,
    edge: Edge,
}

/// Only the first list can affect its winner once the model replies are fixed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Context<A> {
    upper: u128,
    width: u64,
    word: Vec<Ticket<A>>,
}

// Lift even the least positive binary64 mass into the normal range during the fold.
const SCALE: f64 = (1_u128 << 64) as f64;

fn combine(suffix: f64, pass: u128, accept: u128, wanted: u128) -> f64 {
    let pass = pass as f64;
    (pass * suffix + wanted as f64 * SCALE) / (pass + accept as f64)
}

impl<A: Copy + Eq> Context<A> {
    /// Supply the original distinct actions in menu order and the replies in `plan.needs()` order.
    pub fn new(actions: &[A], plan: &Plan, m: &[u64]) -> Result<Self, &'static str> {
        let row = plan.lists().first().ok_or("missing first list")?;
        let (low, high) = (plan.low, plan.high);
        let paid = plan.needs();
        if actions.len() != plan.size
            || paid.len() != m.len()
            || m.iter().any(|x| !(low..=high).contains(x))
        {
            return Err("invalid actions or replies");
        }
        let mut seen = vec![None::<usize>; paid.len()];
        let mut word = Vec::<Ticket<A>>::with_capacity(row.len());
        for &slot in row {
            let i = *paid.get(slot).ok_or("missing paid label")?;
            let first = seen.get_mut(slot).ok_or("missing slot")?;
            let edge = if let Some(j) = *first {
                let ticket = word.get_mut(j).ok_or("missing first endpoint")?;
                if ticket.edge != Edge::Single {
                    return Err("more than two endpoints");
                }
                ticket.edge = Edge::First;
                Edge::Last
            } else {
                *first = Some(word.len());
                Edge::Single
            };
            word.push(Ticket {
                action: *actions.get(i).ok_or("missing action")?,
                prior: *plan.prior.get(slot).ok_or("missing prior")?,
                accept: *m.get(slot).ok_or("missing multiplier")? - low,
                edge,
            });
        }
        Ok(Self {
            upper: u128::from(plan.total) * u128::from(high),
            width: high - low,
            word,
        })
    }

    /// Fold the conditional law in one pass without new draws or model calls. This differs from the marginal policy proportional to prior times multiplier.
    ///
    /// Unsupported actions have zero mass. Return `None` if the scaled estimate of a positive mass falls below the binary64 range. Rounding near the boundary can change this test.
    pub fn probability(&self, action: &A) -> Option<f64> {
        self.mixed(action, 1., 0.)
    }

    // Add any uniform component before rounding a tiny conditional mass to binary64.
    pub(crate) fn mixed(&self, action: &A, keep: f64, uniform: f64) -> Option<f64> {
        if keep == 0. {
            return Some(uniform);
        }
        let mut value = 0.0;
        let mut positive = false;
        let mut active = 0_u64;
        let mut success = 0_u128;
        let mut wanted = 0_u128;
        for (j, ticket) in self.word.iter().rev().enumerate() {
            let hit = ticket.action == *action;
            if j == 0 || ticket.accept == self.width {
                positive = hit;
                value = if hit { SCALE } else { 0.0 };
            } else if ticket.accept != 0 {
                positive |= hit;
                let pass = u128::from(self.width - ticket.accept);
                let accept = u128::from(ticket.accept);
                value = combine(value, pass, accept, if hit { accept } else { 0 });
            }

            // Before this ticket only labels spanning the gap can occur inside it.
            let weight = u128::from(ticket.prior) * u128::from(ticket.accept);
            match ticket.edge {
                Edge::Last => {
                    active += ticket.prior;
                    success += weight;
                    if hit {
                        wanted = weight;
                    }
                }
                Edge::First => {
                    active -= ticket.prior;
                    success -= weight;
                    if hit {
                        wanted = 0;
                    }
                }
                Edge::Single => {}
            }
            if success != 0 {
                // Sum any number of hidden rejections. Pass and success have common denominator U - R(C).
                let pass = self.upper - u128::from(active) * u128::from(self.width);
                value = combine(value, pass, success, wanted);
                positive |= wanted != 0;
            }
        }
        let value = keep * value + SCALE * uniform;
        if !positive {
            Some(uniform)
        } else if value < SCALE * f64::from_bits(1) {
            None
        } else {
            Some(value / SCALE)
        }
    }
}
