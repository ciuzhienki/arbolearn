//! Independent posterior draws from a single batch of partial observations.

use crate::{RandomBits, VisitSampler, rank};
use std::ops::RangeInclusive;

mod guide;
use guide::Guide;
#[cfg(test)]
mod tests;

/// A single request for integer multipliers. Complete the request once, even if several independent draws share it. See [`VisitSampler::posterior`].
#[derive(Debug)]
#[must_use]
pub struct Posterior {
    slots: Vec<usize>,
    counts: Vec<u64>,
    initial: usize,
    stops: Vec<Stop>,
    lo: u64,
    hi: u64,
    upper: u128,
}

#[derive(Debug)]
struct Stop {
    terminal: usize,
    end: usize,
}

impl VisitSampler {
    /// Plan `draws` independent samples with probability proportional to `count[i] * multiplier[i]`. Obtain all requested multipliers in one batch, then call [`Posterior::finish`]. Zero counts never require a reply. The prior is left intact.
    ///
    /// Fix each multiplier before planning, within the given positive bounds and independently of the batch and random stream. Sampling is exact for these integers under independent uniform random words. Rounding a continuous model to integers changes the target. The draws are independent **before** conditioning on the request.
    ///
    /// For a group with count `b` out of `P` and bounds `L..=H`, the chance of requesting at least one of its slots is `1 - ((P-b)L / (bH + (P-b)L))^draws`. Plan for as many replies as there are positive counts.
    ///
    /// On a prepared row of size `n`, with `d` distinct requested slots and `k` draws, planning takes `O((d + k) log(n + 1))` expected work and `O(d + k)` extra space. Temporarily removing slots needs exclusive access only during planning.
    ///
    /// Returns `None` without consuming randomness for zero draws, no positive mass, invalid bounds, overflow of `P * H` in `u128`, or if the draw schedule cannot be reserved.
    ///
    /// ```
    /// use arbolearn_sampling::VisitSampler;
    ///
    /// let mut prior: VisitSampler = [5, 0, 2, 1].into_iter().collect();
    /// let mut tape = [1 << 62, 1 << 63, u64::MAX].into_iter().cycle();
    /// let mut rng = || tape.next().unwrap();
    /// let request = prior.posterior(4, 1..=8, &mut rng).unwrap();
    /// let replies: Vec<_> = request.slots().iter().map(|&i| [1, 4, 2, 8][i]).collect();
    /// let actions = request.finish(&replies, &mut rng).unwrap();
    /// assert_eq!(actions.len(), 4);
    /// assert!(actions.iter().all(|&i| matches!(i, 0 | 2 | 3)));
    /// ```
    pub fn posterior(
        &mut self,
        draws: usize,
        bounds: RangeInclusive<u64>,
        rng: &mut impl RandomBits,
    ) -> Option<Posterior> {
        if bounds.is_empty() {
            return None;
        }
        let (lo, hi) = bounds.into_inner();
        Posterior::prepare(self, draws, lo, hi, |n| rank(n, rng))
    }
}

impl Posterior {
    fn prepare(
        prior: &mut VisitSampler,
        draws: usize,
        lo: u64,
        hi: u64,
        mut pick: impl FnMut(u128) -> u128,
    ) -> Option<Self> {
        if draws == 0 || prior.total() == 0 || lo == 0 || lo > hi {
            return None;
        }
        let upper = prior.total().checked_mul(u128::from(hi))?;
        let mut stops = Vec::new();
        stops.try_reserve_exact(draws).ok()?;
        let mut slots = Vec::new();
        let mut counts = Vec::new();

        // Draw each list's final ticket first. Its label is independent of all earlier tickets. Every list can skip repeats of these labels.
        // Use a fixed table for long batches. Keep the tree for sparse calls and later edits. Reading every count visits fewer than two nodes per slot on average.
        let mut seen = if prior.len() >= 16 && draws / 2 >= prior.len() {
            let mut ends = Vec::with_capacity(prior.len());
            let mut sum = 0;
            for i in 0..prior.len() {
                sum += u128::from(prior.count(i)?);
                ends.push(sum);
            }
            let guide = Guide::new(&ends);
            for _ in 0..draws {
                let terminal = guide.select(&ends, pick(prior.total()))?;
                stops.push(Stop { terminal, end: 0 });
            }
            vec![false; prior.len()]
        } else {
            for _ in 0..draws {
                let terminal = prior.select(pick(prior.total()))?;
                stops.push(Stop { terminal, end: 0 });
            }
            Vec::new()
        };
        let stop = prior.total() * u128::from(lo);
        let width = u128::from(hi - lo);
        let initial;
        {
            let mut pool = Pool {
                prior,
                slots: &mut slots,
                counts: &mut counts,
            };
            for list in &stops {
                if let Some(flag) = seen.get_mut(list.terminal)
                    && std::mem::replace(flag, true)
                {
                    continue;
                }
                pool.remove(list.terminal)?;
            }
            initial = pool.slots.len();
            for list in &mut stops {
                // Keep just discoveries. The mass of a visible event is the stop mass plus the nonterminal mass on all undiscovered slots.
                while width != 0 && pool.prior.total() != 0 {
                    let digit = pick(stop + pool.prior.total() * width);
                    if digit < stop {
                        break;
                    }
                    let i = pool.prior.select((digit - stop) / width)?;
                    pool.remove(i)?;
                }
                list.end = pool.slots.len();
            }
        }
        Some(Self {
            slots,
            counts,
            initial,
            stops,
            lo,
            hi,
            upper,
        })
    }

    /// Distinct original slot indices in the random order required by [`Self::finish`]. Evaluate each slot once, keeping its position.
    #[must_use]
    pub fn slots(&self) -> &[usize] {
        &self.slots
    }

    /// Supply one fixed multiplier per requested slot in request order. Use fresh random words, for example by continuing the same `rng`. Returns original slot indices in draw order. Repeated winners are possible. A missing, extra, or out-of-range reply returns `None` without drawing further random words.
    ///
    /// After validation, resolution takes `O(d + k)` expected work and `O(d + k)` space for `d` distinct requests and `k` draws, including integer rank retries under independent uniform random words.
    pub fn finish(self, multipliers: &[u64], rng: &mut impl RandomBits) -> Option<Vec<usize>> {
        self.resolve(multipliers, |n| rank(n, rng))
    }

    fn resolve(
        self,
        multipliers: &[u64],
        mut pick: impl FnMut(u128) -> u128,
    ) -> Option<Vec<usize>> {
        if multipliers.len() != self.slots.len()
            || multipliers.iter().any(|x| !(self.lo..=self.hi).contains(x))
        {
            return None;
        }

        let mut prefix = Prefix::new(&self, multipliers);
        let mut replies = self.slots.iter().zip(self.counts).zip(multipliers);
        for ((_, p), &m) in replies.by_ref().take(self.initial) {
            prefix.add(p, m, self.hi);
        }
        let mut out = Vec::with_capacity(self.stops.len());
        for list in self.stops {
            let mut winner = None;
            while prefix.seen < list.end {
                let ((&i, p), &m) = replies.next()?;
                if winner.is_none() {
                    winner = prefix.hidden(&self.slots, &mut pick).or_else(|| {
                        (pick(u128::from(self.hi - self.lo)) < u128::from(m - self.lo)).then_some(i)
                    });
                }
                // Even after a win, later draws skip these discoveries.
                prefix.add(p, m, self.hi);
            }
            out.push(
                winner
                    .or_else(|| prefix.hidden(&self.slots, &mut pick))
                    .unwrap_or(list.terminal),
            );
        }
        Some(out)
    }
}

// Undo the temporary mask before the model sees the request. Neither the full prior nor a scratch row of menu width is retained in the plan.
struct Pool<'a> {
    prior: &'a mut VisitSampler,
    slots: &'a mut Vec<usize>,
    counts: &'a mut Vec<u64>,
}

impl Pool<'_> {
    fn remove(&mut self, slot: usize) -> Option<()> {
        let p = self.prior.set(slot, 0)?;
        if p != 0 {
            self.slots.push(slot);
            self.counts.push(p);
        }
        Some(())
    }
}

impl Drop for Pool<'_> {
    fn drop(&mut self) {
        for (&i, &p) in self.slots.iter().zip(&*self.counts) {
            self.prior.restore(i, p);
        }
    }
}

// A gap before a visible event may hide accepted tickets on known slots.
// Integrate the rejected ones. The total left is exactly the visible mass plus the mass of all hidden successes, always at least P * L.
struct Prefix {
    accepted: Vec<u128>,
    guide: Option<Guide>,
    seen: usize,
    total: u128,
}

impl Prefix {
    fn new(request: &Posterior, multipliers: &[u64]) -> Self {
        // Each list needs at most one lookup for a hidden winner. Build a guide only if the binary search budget exceeds a linear pass by a constant factor.
        let mut sum = 0;
        let accepted = request
            .counts
            .iter()
            .zip(multipliers)
            .map(|(&p, &m)| {
                sum += u128::from(p) * u128::from(m - request.lo);
                sum
            })
            .collect::<Vec<_>>();
        let d = accepted.len();
        let guide = (sum > 0
            && d >= 16
            && request.stops.len().saturating_mul(1 + d.ilog2() as usize) > 8 * d)
            .then(|| Guide::new(&accepted));
        Self {
            accepted,
            guide,
            seen: 0,
            total: request.upper,
        }
    }

    fn add(&mut self, count: u64, m: u64, hi: u64) {
        let p = u128::from(count);
        self.total -= p * u128::from(hi - m);
        self.seen += 1;
    }

    fn hidden(&self, slots: &[usize], pick: &mut impl FnMut(u128) -> u128) -> Option<usize> {
        let mass = *self.accepted.get(self.seen.checked_sub(1)?)?;
        if mass == 0 {
            return None;
        }
        let digit = pick(self.total);
        if digit >= mass {
            return None;
        }
        // The digit lies in this prefix, so the complete table gives the same slot. Before the hit test the uniform range covers the final accepted mass. Each bucket therefore has hit probability at most its width divided by that mass, even as the prefix grows.
        let i = match &self.guide {
            Some(table) => table.select(&self.accepted, digit)?,
            None => self
                .accepted
                .get(..self.seen)?
                .partition_point(|&end| end <= digit),
        };
        slots.get(i).copied()
    }
}
