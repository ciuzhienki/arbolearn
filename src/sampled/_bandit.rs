//! Sparse per-player selection. Never construct the Cartesian product of actions.

use super::_math::Math;
use super::_schedule::RoundSums;
use super::{Config, Error, Move, Rng, Width};
use crate::rng::index;
use std::collections::HashMap;

struct Arm<A, L> {
    action: A,
    links: L,
    visits: u32,
    mean: f64,
    loss: f64,
}

struct Draw {
    slot: usize,
    /// Inverse sampling probability with implicit exploration (EXP3-IX).
    scale: f64,
}

/// A proposal stays private to this simulation until all payoffs pass validation.
pub(super) struct Selection<A> {
    pub(super) action: A,
    draw: Draw,
    swap: usize,
}

/// All nodes share one sparse Fisher-Yates table. An unvisited node pays nothing for shuffling. Only displaced indices need an entry.
pub(super) struct Shuffle {
    swaps: HashMap<(usize, usize), usize>,
    // No index below this value has ever been displaced. A small prefix of a huge action space usually stays below it.
    first: usize,
}

impl Default for Shuffle {
    fn default() -> Self {
        Self {
            swaps: HashMap::new(),
            first: usize::MAX,
        }
    }
}

impl Shuffle {
    fn proposed(&self, node: usize, swap: usize) -> usize {
        self.swaps.get(&(node, swap)).copied().unwrap_or(swap)
    }

    fn commit(&mut self, node: usize, start: usize, swap: usize) -> usize {
        let first = if start < self.first {
            start
        } else {
            self.swaps.remove(&(node, start)).unwrap_or(start)
        };
        if swap == start {
            first
        } else {
            self.first = self.first.min(swap);
            self.swaps.insert((node, swap), first).unwrap_or(swap)
        }
    }
}

pub(super) struct Bandit<A, L = ()> {
    count: Option<usize>,
    joint: bool,
    math: Math,
    visits: u32,
    last_simulation: u32,
    arms: Vec<Arm<A, L>>,
}

impl<A: Copy> Bandit<A> {
    pub(super) fn new(count: Option<usize>, joint: bool, math: Math) -> Self {
        Self::with_links(count, joint, math)
    }
}

impl<A: Copy, L: Default> Bandit<A, L> {
    pub(super) fn with_links(count: Option<usize>, joint: bool, math: Math) -> Self {
        Self {
            count,
            joint,
            math,
            visits: 0,
            last_simulation: 0,
            arms: Vec::new(),
        }
    }

    pub(super) fn enter(
        &mut self,
        count: Option<usize>,
        joint: bool,
        simulation: u32,
    ) -> Result<(), Error> {
        if self.count != count || self.joint != joint {
            return Err(Error::InconsistentInformation);
        }
        if self.last_simulation == simulation {
            return Err(Error::RepeatedInformation);
        }
        self.last_simulation = simulation;
        Ok(())
    }

    pub(super) fn clear_stamp(&mut self) {
        self.last_simulation = 0;
    }

    pub(super) fn select<const RESUME: bool>(
        &self,
        config: Config,
        rng: &mut Rng,
        shuffle: &mut Shuffle,
        weights: &mut Vec<f64>,
        id: usize,
        action: impl FnOnce(usize) -> A,
    ) -> Result<Selection<A>, Error> {
        let width = match (self.count, config.width) {
            (Some(n), Width::All) => n,
            (count, _) => count
                .unwrap_or(usize::MAX)
                .min(crate::alloc::sqrt_width(u64::from(self.visits)) as usize),
        };
        let draw = if self.joint {
            self.exp3_ix(width, rng, weights)?
        } else {
            let slot = self.next_slot(width, config.exploration, rng);
            Draw { slot, scale: 0.0 }
        };
        let mut swap = draw.slot;
        let chosen = if draw.slot == self.arms.len() {
            let i = if let Some(n) = self.count {
                let limit = if config.width == Width::Ranked {
                    width
                } else {
                    n
                };
                swap += index(rng, limit - draw.slot);
                if RESUME {
                    shuffle.proposed(id, swap)
                } else {
                    // A failed one-shot search drops the entire table.
                    shuffle.commit(id, draw.slot, swap)
                }
            } else {
                rng.next_u64() as usize
            };
            action(i)
        } else {
            self.arms
                .get(draw.slot)
                .ok_or(Error::InconsistentInformation)?
                .action
        };
        Ok(Selection {
            action: chosen,
            draw,
            swap,
        })
    }

    pub(super) fn visits(&self) -> u32 {
        self.visits
    }

    pub(super) fn mean(&self, slot: usize) -> f64 {
        self.arms
            .get(slot)
            .map_or(f64::NEG_INFINITY, |arm| arm.mean)
    }

    pub(super) fn arm(&self, slot: usize) -> Option<(A, u32, &L)> {
        self.arms.get(slot).map(|a| (a.action, a.visits, &a.links))
    }

    pub(super) fn next_slot(&self, width: usize, c: f64, rng: &mut Rng) -> usize {
        if self.arms.len() < width {
            return self.arms.len();
        }
        if self.arms.len() == 1 {
            return 0;
        }
        let index_rule = crate::alloc::Index::uct(c, self.math.log_count(f64::from(self.visits)));
        let mut best = f64::NEG_INFINITY;
        let mut slot = 0;
        let mut ties = 0;
        for (i, arm) in self.arms.iter().enumerate() {
            let score = index_rule.score(index_rule.scaled(arm.mean), 0., u64::from(arm.visits), 0);
            if score > best {
                best = score;
                slot = i;
                ties = 1;
            } else if score == best {
                ties += 1;
                if index(rng, ties) == 0 {
                    slot = i;
                }
            }
        }
        slot
    }

    /// All unseen arms have cumulative loss zero, so one bucket covers their mass.
    /// Sampling inside it needs just one step of the lazy shuffle.
    fn exp3_ix(&self, width: usize, rng: &mut Rng, weights: &mut Vec<f64>) -> Result<Draw, Error> {
        if width == 1 {
            return Ok(Draw {
                slot: 0,
                scale: 0.0,
            });
        }
        let k = width as f64;
        // Neu (2015), anytime EXP3-IX. Rescale the entire loss history when the learning rate changes. Subtract the least loss to avoid underflow.
        let log_k = self.math.log_count(k);
        let eta = (2.0 * log_k / (k * (f64::from(self.visits) + 1.0))).sqrt();
        let unseen = width - self.arms.len();
        let least = if unseen > 0 {
            0.0
        } else {
            self.arms
                .iter()
                .map(|a| a.loss)
                .fold(f64::INFINITY, f64::min)
        };
        let mass = |loss: f64| self.math.weight((least - loss) * eta);
        // Draw from the same weights used for the denominator. All players and information sets reuse this scratch slice.
        let buckets = self.arms.len() + usize::from(unseen != 0);
        if weights.len() < buckets {
            weights.resize(buckets, 0.0);
        }
        let mut total = 0.0;
        for (arm, dest) in self.arms.iter().zip(weights.iter_mut()) {
            *dest = mass(arm.loss);
            total += *dest;
        }
        let sum = unseen as f64 + total;
        // Unseen actions share the last bucket. The loss update uses the probability of a single action inside it.
        if unseen != 0 {
            *weights.get_mut(self.arms.len()).ok_or(Error::NoActions)? = unseen as f64;
        }
        let (slot, bucket) = crate::rng::draw_mass(weights.iter().take(buckets).copied(), sum, rng)
            .ok_or(Error::NoActions)?;
        let weight = if slot == self.arms.len() { 1. } else { bucket };
        Ok(Draw {
            slot,
            scale: 1. / (weight / sum + eta * 0.5),
        })
    }

    /// Install the draw and return whether it materialized a new action.
    pub(super) fn update<const RESUME: bool>(
        &mut self,
        id: usize,
        shuffle: &mut Shuffle,
        choice: &Selection<A>,
        value: f64,
        (lo, hi): (f64, f64),
    ) -> Result<bool, Error> {
        debug_assert!(!self.joint || (lo..=hi).contains(&value));
        let draw = &choice.draw;
        let added = draw.slot == self.arms.len();
        if added && RESUME && self.count.is_some() {
            shuffle.commit(id, draw.slot, choice.swap);
        }
        let joint = self.joint;
        let arm = self.record(draw.slot, choice.action, value, None)?;
        if joint {
            arm.loss += draw.scale * ((hi - value) / (hi - lo));
        }
        Ok(added)
    }

    pub(super) fn observe(
        &mut self,
        slot: usize,
        action: A,
        value: f64,
        sums: Option<(&mut RoundSums, bool)>,
    ) -> Result<(bool, &mut L), Error> {
        let added = slot == self.arms.len();
        Ok((added, &mut self.record(slot, action, value, sums)?.links))
    }

    fn record(
        &mut self,
        slot: usize,
        action: A,
        value: f64,
        sums: Option<(&mut RoundSums, bool)>,
    ) -> Result<&mut Arm<A, L>, Error> {
        if slot == self.arms.len() {
            self.arms.push(Arm {
                action,
                visits: 0,
                mean: 0.0,
                loss: 0.0,
                links: L::default(),
            });
        }
        let arm = self
            .arms
            .get_mut(slot)
            .ok_or(Error::InconsistentInformation)?;
        self.visits += 1;
        if let Some((sums, cache)) = sums {
            sums.observe(slot, &mut arm.visits, &mut arm.mean, value, cache);
        } else {
            arm.visits += 1;
            arm.mean = crate::root::mean_step(arm.mean, value, u64::from(arm.visits)).0;
        }
        Ok(arm)
    }

    pub(super) fn policy(&self) -> impl ExactSizeIterator<Item = Move<A>> + '_ {
        self.arms.iter().map(|a| Move {
            action: a.action,
            visits: a.visits,
            mean: a.mean,
            probability: f64::from(a.visits) / f64::from(self.visits),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huge_uct_bonuses_preserve_the_order_and_the_rng() {
        // With raw scores two arms overflow even though the second has
        // twice the evidence. The unique maximum cannot consume a tie draw.
        for math in [Math::Native, Math::Portable] {
            let mut bandit = Bandit::new(Some(3), false, math);
            for arm in [0, 1, 1, 2, 2, 2, 2, 2] {
                bandit.record(arm, arm, f64::MAX * 0.75, None).unwrap();
            }
            for seed in 0..32 {
                let mut rng = Rng::new(seed);
                let state = rng.state();
                assert_eq!(bandit.next_slot(3, f64::MAX, &mut rng), 0);
                assert_eq!(rng.state(), state);
            }
        }
    }

    #[test]
    fn interleaved_shuffles_match_dense_permutations_through_the_last_draw() {
        for seed in 0..24 {
            let mut rng = Rng::new(seed);
            let mut shuffle = Shuffle::default();
            let mut tables = [1, 2, 7, 16, 255, 601].map(|width| (0..width).collect::<Vec<_>>());
            for start in 0..601 {
                for (id, table) in tables.iter_mut().enumerate() {
                    if start >= table.len() {
                        continue;
                    }
                    let swap = start + index(&mut rng, table.len() - start);
                    table.swap(start, swap);
                    for _ in 0..2 {
                        assert_eq!(shuffle.proposed(id, swap), table[start]);
                    }
                    assert_eq!(shuffle.commit(id, start, swap), table[start]);
                }
            }
            assert!(shuffle.swaps.is_empty());
        }
    }

    // The oracle keeps a full loss per action in game order. Reconstruct probabilities independently of the sparse shuffle and unseen bucket.
    #[test]
    fn exp3_ix_matches_dense_probabilities_on_every_draw() {
        compare_with_dense(Math::Native);
    }

    #[test]
    fn exp3_ix_matches_dense_probabilities_with_portable_math() {
        compare_with_dense(Math::Portable);
    }

    fn compare_with_dense(math: Math) {
        let mut total = 0;
        let mut largest_step = 0.0_f64;
        let mut largest_replay = 0.0_f64;
        for width in [2, 3, 11, 47] {
            for seed in 0..8 {
                let mut rng = Rng::new(seed);
                let mut shuffle = Shuffle::default();
                let mut weights = Vec::new();
                let mut bandit = Bandit::new(Some(width), true, math);
                let mut loss = vec![0.0; width];
                let mut replay = loss.clone();
                let k = width as f64;
                for t in 1..=512 {
                    let eta = (2.0 * k.ln() / (k * f64::from(t))).sqrt();
                    let denominator = loss.iter().map(|&l| f64::exp(-eta * l)).sum::<f64>();
                    let choice = bandit
                        .select::<true>(
                            Config::default(),
                            &mut rng,
                            &mut shuffle,
                            &mut weights,
                            0,
                            |a| a,
                        )
                        .unwrap();
                    let (draw, action) = (&choice.draw, choice.action);
                    let probability = f64::exp(-eta * loss[action]) / denominator;
                    let inverse = 1.0 / (probability + eta / 2.0);
                    let relative = (draw.scale / inverse - 1.0).abs();
                    largest_step = largest_step.max(relative);
                    assert!(relative < 1e-12, "{width} {seed} {t} {relative}");
                    // Also quantify how rescaling and summation order feed back into subsequent losses in a separate replay.
                    let z = replay.iter().map(|&l| f64::exp(-eta * l)).sum::<f64>();
                    let p = f64::exp(-eta * replay[action]) / z;
                    let other = 1. / (p + eta / 2.);
                    largest_replay = largest_replay.max((draw.scale / other - 1.).abs());
                    let value = 2.0 * rng.open01() - 1.0;
                    replay[action] += (1.0 - value) * 0.5 * other;
                    // Compare distributions conditioned on the same history.
                    loss[action] += (1.0 - value) * 0.5 * draw.scale;
                    bandit
                        .update::<true>(0, &mut shuffle, &choice, value, (-1., 1.))
                        .unwrap();
                    assert_eq!(bandit.arms[draw.slot].loss, loss[action]);
                    total += 1;
                }
            }
        }
        println!(
            "dense EXP3-IX checks={total} max step={largest_step:e} replay={largest_replay:e}"
        );
    }
}
