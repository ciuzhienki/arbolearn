//! Two distinct uses of the same replies. A pair keeps the exact posterior marginal.
//! A redistribution preserves the total probability of the paid set.

use super::{Plan, below, product};

#[cfg(test)]
#[path = "coupling_tests.rs"]
mod tests;

/// Indices into `Plan::needs`. The order matters. Only the first ticket of this same list has the required joint law with the original winner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair {
    first: usize,
    winner: usize,
    forward: u128,
    reverse: u128,
}

impl Pair {
    fn new(first: usize, winner: usize, m: &[u64], high: u64) -> Option<Self> {
        let i = *m.get(first)?;
        let j = *m.get(winner)?;
        Some(Self {
            first,
            winner,
            forward: product(high - i, j),
            reverse: product(high - j, i),
        })
    }

    /// A draw from the original prior.
    pub fn first(&self) -> usize {
        self.first
    }

    /// The ordinary posterior draw. Pair generation consumes exactly the same digits as `Plan::finish`.
    pub fn winner(&self) -> usize {
        self.winner
    }

    /// Another posterior draw coupled to the first ticket. The multiplier never decreases. Do not count the ordinary and coupled draws as independent samples.
    pub fn play(&self, next: &mut impl FnMut() -> u64) -> usize {
        self.sample(&mut |limit| below(next, limit))
    }

    fn sample(&self, pick: &mut impl FnMut(u128) -> u128) -> usize {
        if self.forward > self.reverse && (self.reverse == 0 || pick(self.forward) >= self.reverse)
        {
            self.winner
        } else {
            self.first
        }
    }

    /// Mass of the played slot given both proposals, before the final coin.
    pub fn probability(&self, slot: usize) -> f64 {
        if self.forward <= self.reverse {
            return f64::from(slot == self.first);
        }
        let mass = if slot == self.winner {
            self.forward - self.reverse
        } else if slot == self.first {
            self.reverse
        } else {
            0
        };
        mass as f64 / self.forward as f64
    }

    /// Estimate the posterior mean minus the prior mean using the unordered pair. The two directions have relative masses `forward` and `reverse`. Their sum is at most the squared upper bound.
    pub fn gain(&self, scores: &[f64]) -> Option<f64> {
        let first = *scores.get(self.first)?;
        let winner = *scores.get(self.winner)?;
        if !(-1.0..=1.0).contains(&first) || !(-1.0..=1.0).contains(&winner) {
            return None;
        }
        if self.forward == self.reverse {
            return Some(0.);
        }
        let change = if self.forward > self.reverse {
            winner - first
        } else {
            first - winner
        };
        let excess = self.forward.abs_diff(self.reverse);
        Some(change * (excess as f64 / (self.forward + self.reverse) as f64))
    }
}

impl Plan {
    /// Keep the original proposals. Call `Pair::play` only after all lists have finished to preserve the ordinary stream up to this point.
    pub fn paired(
        self,
        m: &[u64],
        next: &mut impl FnMut() -> u64,
    ) -> Result<Vec<Pair>, &'static str> {
        self.resolve(m, next, |i, j| Pair::new(i, j, m, self.high))
    }

    /// Keep all unpaid probabilities unchanged. Multiply only the paid weights by their multipliers and normalize within that set.
    /// Supply the same complete prior in the original action order.
    pub fn redistribute<'a>(
        &'a self,
        prior: &'a [u64],
        m: &'a [u64],
    ) -> Result<Redistribution<'a>, &'static str> {
        self.check_multipliers(m)?;
        if prior.len() != self.size
            || prior.contains(&0)
            || prior.iter().try_fold(0_u64, |z, &p| z.checked_add(p)) != Some(self.total)
        {
            return Err("expected the original prior");
        }
        let mut count = 0;
        let mut weight = 0;
        for ((&i, &p), &x) in self.needs.iter().zip(&self.prior).zip(m) {
            if prior.get(i) != Some(&p) {
                return Err("changed paid prior");
            }
            count += p;
            weight += product(p, x);
        }
        Ok(Redistribution {
            prior,
            paid: &self.needs,
            m,
            total: self.total,
            count,
            weight,
        })
    }
}

/// An explicit action policy on a fixed paid set. Indices here refer to the original menu. A draw can select an unpaid action. Its score remains unknown.
pub struct Redistribution<'a> {
    prior: &'a [u64],
    paid: &'a [usize],
    m: &'a [u64],
    total: u64,
    count: u64,
    weight: u128,
}

impl Redistribution<'_> {
    pub fn probability(&self, action: usize) -> Option<f64> {
        let &p = self.prior.get(action)?;
        if let Ok(k) = self.paid.binary_search(&action) {
            Some(
                (self.count as f64 / self.total as f64)
                    * (product(p, *self.m.get(k)?) as f64 / self.weight as f64),
            )
        } else {
            Some(p as f64 / self.total as f64)
        }
    }

    /// Return a fresh prior sample and the improved action. Reusing a ticket that generated this paid set would change the conditional prior.
    pub fn play(&self, next: &mut impl FnMut() -> u64) -> Option<(usize, usize)> {
        self.sample(&mut |bound| below(next, bound))
    }

    fn sample(&self, pick: &mut impl FnMut(u128) -> u128) -> Option<(usize, usize)> {
        let mut rank = pick(u128::from(self.total));
        let initial = self.prior.iter().position(|&p| {
            if rank < u128::from(p) {
                return true;
            }
            rank -= u128::from(p);
            false
        })?;
        let Ok(k) = self.paid.binary_search(&initial) else {
            return Some((initial, initial));
        };
        let current = *self.m.get(k)?;
        let mut rank = pick(self.weight);
        for (&i, &m) in self.paid.iter().zip(self.m) {
            let p = *self.prior.get(i)?;
            let width = product(p, m);
            if rank < width {
                let action = if rank >= product(p, current) {
                    i
                } else {
                    initial
                };
                return Some((initial, action));
            }
            rank -= width;
        }
        None
    }
}
