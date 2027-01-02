//! Prove a strictly best action for all later synchronous checks of this solve.

use super::{Error, Mdp, Row};
use crate::Branch;

#[cfg(test)]
mod _tests;

// Every class must send all its outcomes into a single class. For example, in a periodic model, common increases within each phase cancel in comparisons even if the phases drift apart.
struct Class {
    parent: usize,
    size: usize,
    destination: usize,
    low: f64,
    high: f64,
}

impl Class {
    fn root(classes: &mut [Self], mut state: usize) -> Option<usize> {
        while classes.get(state)?.parent != state {
            let parent = classes.get(state)?.parent;
            let root = classes.get(parent)?.parent;
            classes.get_mut(state)?.parent = root;
            state = root;
        }
        Some(state)
    }

    // Add one transition. Joining two destination classes also joins their destinations.
    // Each iteration either stops or removes a root, including on cycles.
    fn connect(classes: &mut [Self], state: usize, mut to: usize) -> Option<()> {
        let from = Self::root(classes, state)?;
        let mut other = classes.get(from)?.destination;
        if other == usize::MAX {
            classes.get_mut(from)?.destination = to;
            return Some(());
        }
        while other != to {
            let mut a = Self::root(classes, other)?;
            let mut b = Self::root(classes, to)?;
            if a == b {
                break;
            }
            if classes.get(a)?.size < classes.get(b)?.size {
                std::mem::swap(&mut a, &mut b);
            }
            classes.get_mut(b)?.parent = a;
            classes.get_mut(a)?.size += classes.get(b)?.size;
            other = classes.get(a)?.destination;
            to = classes.get(b)?.destination;
            if other == usize::MAX {
                classes.get_mut(a)?.destination = to;
                break;
            }
            if to == usize::MAX {
                break;
            }
        }
        Some(())
    }
}

pub(super) struct Fixed {
    classes: Vec<Class>,
    gaps: Vec<f64>,
    discount: f64,
    slack: f64,
    include_zero: bool,
    pub(super) active: bool,
    pub(super) check: usize,
}

pub(super) const FIRST: usize = 10;

impl Fixed {
    pub(super) fn new(model: &Mdp, values: &[f64], gamma: f64) -> Option<Self> {
        let n = model.states();
        if model.actions() <= 3 || gamma <= 0. || gamma >= 1. {
            return None;
        }
        // Require more than one stochastic action per state on average. Limit optional storage to one eighth of the action, legal index, and outcome payload.
        let mut bytes = n.saturating_mul(model.actions() * size_of::<Vec<Branch>>());
        let mut stochastic = 0;
        for row in &*model.rows {
            for &a in &row.legal {
                let count = row.actions.get(a)?.len();
                bytes = bytes.saturating_add(size_of::<usize>() + count * size_of::<Branch>());
                stochastic += usize::from(count > 1);
            }
        }
        if stochastic <= n || bytes / 8 / n < size_of::<Class>() + size_of::<f64>() {
            return None;
        }
        let mut gaps = Vec::new();
        let mut classes = Vec::new();
        gaps.try_reserve_exact(n).ok()?;
        classes.try_reserve_exact(n).ok()?;
        gaps.resize(n, 0.);
        classes.extend((0..n).map(|s| Class {
            parent: s,
            size: 1,
            destination: usize::MAX,
            low: 0.,
            high: 0.,
        }));

        let mut include_zero = model.rows.iter().any(|row| row.legal.is_empty());
        let mut error = f64::EPSILON;
        let mut reward = 0_f64;
        for (state, row) in model.rows.iter().enumerate() {
            for &a in &row.legal {
                let law = row.actions.get(a)?;
                let mut mass = 0.;
                for edge in law {
                    mass += edge.probability;
                    reward = reward.max(edge.reward.abs());
                    include_zero |= edge.discount != 1.;
                    if !include_zero {
                        Class::connect(&mut classes, state, edge.next)?;
                    }
                }
                error = error
                    .max((mass - 1.).abs())
                    .max(law.len() as f64 * f64::EPSILON);
            }
        }
        for state in 0..n {
            let root = if include_zero {
                0
            } else {
                Class::root(&mut classes, state)?
            };
            classes.get_mut(state)?.parent = root;
        }
        // As for Rivals, one score differs from its normalized real reference by at most 11bM for b = error. Choose M large enough that even the losing scores stay finite and within M on *every* later continuation. Round all bounds outward.
        let discount = (1. - gamma).next_down();
        let margin = 32. * error;
        let denominator = (discount - margin).next_down();
        if denominator <= 0. || error >= 1. / 64. {
            return None;
        }
        let radius = values.iter().fold(
            (reward / denominator).next_up().max(f64::MIN_POSITIVE),
            |r, x| r.max(x.abs()),
        );
        if radius > f64::MAX / 16. {
            return None;
        }
        Some(Self {
            classes,
            gaps,
            discount,
            include_zero,
            slack: (2. * margin * radius).next_up(),
            active: false,
            check: FIRST,
        })
    }

    fn certify(
        &mut self,
        model: &Mdp,
        values: &[f64],
        gamma: f64,
        next: &[f64],
    ) -> Result<(), Error> {
        for class in &mut self.classes {
            class.low = if self.include_zero { 0. } else { f64::INFINITY };
            class.high = if self.include_zero {
                0.
            } else {
                f64::NEG_INFINITY
            };
        }
        let mut span = 0_f64;
        for (state, (old, new)) in values.iter().zip(next).enumerate() {
            let root = self.classes.get(state).ok_or(Error::Shape)?.parent;
            let class = self.classes.get_mut(root).ok_or(Error::Shape)?;
            let delta = new - old;
            class.low = class.low.min(delta.next_down());
            class.high = class.high.max(delta.next_up());
            span = span.max(class.high - class.low);
        }
        // Compare each future continuation with this anchor. The maximum within-class span of the difference grows from S to at most span + gamma * S + slack.
        // Hence no gap can shrink by more than `(gamma * span + slack) / (1 - gamma)`.
        let threshold =
            (gamma.mul_add(span.next_up(), self.slack).next_up() / self.discount).next_up();
        let mut saved = 0;
        let mut pending = false;
        for (gap, row) in self.gaps.iter_mut().zip(&*model.rows) {
            if *gap > threshold {
                *gap = f64::INFINITY;
                saved += row.legal.len().saturating_sub(1);
            } else {
                pending |= row.legal.len() > 1;
            }
        }
        self.active = saved >= model.states();
        self.check = if pending {
            self.check.saturating_mul(2)
        } else {
            usize::MAX
        };
        Ok(())
    }

    pub(super) fn apply(
        &mut self,
        model: &Mdp,
        choices: &mut [Option<usize>],
        values: &[f64],
        gamma: f64,
        next: &mut [f64],
        check: bool,
    ) -> Result<f64, Error> {
        let mut residual = 0_f64;
        for (((row, gap), choice), (q, old)) in model
            .rows
            .iter()
            .zip(&mut self.gaps)
            .zip(choices)
            .zip(next.iter_mut().zip(values))
        {
            *q = if row.legal.is_empty() {
                0.
            } else if gap.is_infinite() {
                let law = row
                    .actions
                    .get(choice.ok_or(Error::Shape)?)
                    .ok_or(Error::Shape)?;
                Mdp::score(law, gamma, values)?
            } else {
                let (action, score) = if check {
                    best_two(row, gamma, values, gap)?
                } else {
                    Mdp::best_action(row, gamma, values)?.ok_or(Error::Shape)?
                };
                *choice = Some(action);
                score
            };
            residual = residual.max((*q - old).abs());
        }
        if check {
            self.certify(model, values, gamma, next)?;
        }
        Ok(residual)
    }
}

// Keep the first score itself even when a later equal score has the opposite zero sign.
fn best_two(row: &Row, gamma: f64, values: &[f64], gap: &mut f64) -> Result<(usize, f64), Error> {
    let mut second = f64::NEG_INFINITY;
    let best = arbolearn_numerics::rank::scan(
        crate::kernel::expand(row, None, gamma, values),
        |&score| {
            second = second.max(score);
        },
    )?
    .ok_or(Error::Shape)?;
    *gap = best.1 - second;
    Ok(best)
}
