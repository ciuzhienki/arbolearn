//! The rules of chance nodes that experiments compare with that of the library (`docs/open-questions.md`, deficit tracking and control variate at chance nodes).

use super::NONE;
use crate::game::Utility;
use crate::search::Environment;
use crate::search::Search;

/// The fraction of the golden ratio, whose multiples spread over the unit interval most evenly.
const GOLDEN: f64 = 0.618_033_988_749_894_9;

/// How chance nodes allocate and estimate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChanceRule {
    /// The rule of the library: visits by deficit against the probabilities, and the probability-weighted mean of the visited outcomes blended with the afterstate value.
    #[default]
    Library,
    /// Every visit samples an outcome; the estimate is that of the library.
    Sampled,
    /// Every visit samples an outcome; the estimate is the mean of the returns weighted by visits, as engines that sample nature average.
    SampledMean,
    /// Visits by deficit; the estimate corrects the afterstate value by the improvement on the visited outcomes.
    ControlVariate,
    /// The rule of the library with ties among equal deficits broken at random.
    Tied,
    /// Visit `n` of a node goes to the outcome at which the distribution function of the outcomes passes `frac(u + n * GOLDEN)`, with a phase `u` per node; the estimate is that of the library.
    Phased,
    /// The visits of [`ChanceRule::Phased`], with the visited outcomes weighted by their probability divided by the chance that a fair sample of as many outcomes includes them.
    Inclusion,
    /// The outcome with the least `(n_k + u_k) / p_k`, with `u_k` hashed per node and outcome, and the weights of [`ChanceRule::Inclusion`].
    Ordered,
}

impl<G: Environment> Search<G> {
    /// Allocates under the rules that do not track deficits as the library does, and says whether the rule of this search is one of them.
    pub(super) fn allocate_by_rule(
        &mut self,
        node: u32,
        at_root: bool,
        k: u32,
        blocked: &[u32],
        out: &mut Vec<(u32, u32)>,
    ) -> bool {
        let rule = self.chance_rule;
        if matches!(rule, ChanceRule::Library | ChanceRule::ControlVariate) {
            return false;
        }
        let len = self.store.node(node).map_or(0, |n| n.len);
        let open: Vec<(u32, f64)> = (0..len)
            .filter(|&e| self.in_support(at_root, e) && !blocked.contains(&e))
            .map(|e| (e, self.store.probability(node, e)))
            .filter(|&(_, p)| p > 0.0)
            .collect();
        let mass: f64 = open.iter().map(|o| o.1).sum();
        if open.is_empty() || mass <= 0.0 {
            return true;
        }
        let taken = |e: u32| {
            self.store.stat(node, e).map_or(0, |i| {
                let s = &self.store.stats;
                s.visits.get(i).copied().unwrap_or(0) + s.flight.get(i).copied().unwrap_or(0)
            })
        };
        let taken: Vec<u64> = open.iter().map(|&(e, _)| taken(e)).collect();
        let before: u64 = self
            .store
            .touched(node)
            .map(|i| self.store.stats.visits[i] + self.store.stats.flight[i])
            .sum();
        let phase = unit(self.config.seed, node);
        let mut units = vec![0_u32; open.len()];
        for t in 0..k {
            let pick = match rule {
                ChanceRule::Tied => {
                    let total = (taken.iter().sum::<u64>() + u64::from(t) + 1) as f64;
                    let deficits: Vec<f64> = (0..open.len())
                        .map(|j| open[j].1 / mass * total - (taken[j] + u64::from(units[j])) as f64)
                        .collect();
                    let best = deficits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let ties: Vec<usize> =
                        (0..open.len()).filter(|&j| deficits[j] == best).collect();
                    ties[crate::rng::index(&mut self.rng, ties.len())]
                }
                ChanceRule::Ordered => {
                    (0..open.len())
                        .map(|j| {
                            let offset = unit(self.config.seed ^ u64::from(open[j].0) << 32, node);
                            (
                                j,
                                ((taken[j] + u64::from(units[j])) as f64 + offset) / open[j].1,
                            )
                        })
                        .fold(
                            (0, f64::INFINITY),
                            |best, c| if c.1 < best.1 { c } else { best },
                        )
                        .0
                }
                ChanceRule::Phased | ChanceRule::Inclusion => {
                    let x = (phase + (before + u64::from(t)) as f64 * GOLDEN).fract();
                    at(&open, x * mass)
                }
                _ => {
                    crate::rng::draw_mass(open.iter().map(|o| o.1), mass, &mut self.rng)
                        .expect("positive chance mass")
                        .0
                }
            };
            units[pick] += 1;
        }
        out.extend(
            open.iter()
                .zip(&units)
                .filter(|&(_, &n)| n > 0)
                .map(|(&(e, _), &n)| (e, n)),
        );
        true
    }

    /// The sum of a chance node under the rules that the experiments compare with that of the library, or `None` under the rule of the library: the mean of the returns weighted by visits after sampling, or the afterstate value corrected by the improvement on the visited outcomes, `z + sum_k p_k (Q_k - U(c_k))`, scaled by the count of the node.
    pub(super) fn chance_rule_sum(
        &self,
        node: u32,
        outcomes: &[(f64, G::Utility, u64)],
    ) -> Option<G::Utility> {
        let info = self.store.node(node)?;
        let visits: u64 = outcomes.iter().map(|o| o.2).sum();
        match self.chance_rule {
            ChanceRule::SampledMean if visits > 0 => {
                let mean = outcomes.iter().fold(G::Utility::zero(), |acc, &(_, v, n)| {
                    acc.plus_scaled(v, n as f64 / visits as f64)
                });
                let base = if info.afterstate {
                    info.eval
                } else {
                    G::Utility::zero()
                };
                Some(base.plus_scaled(mean, visits as f64))
            }
            ChanceRule::ControlVariate if info.afterstate => {
                // The outcomes in the order `refresh_chance` pushed them: the touched edges whose child has a value.
                let mut corrected = info.eval;
                let mut k = 0;
                for i in self.store.touched(node) {
                    let s = &self.store.stats;
                    let child = s.child.get(i).copied().unwrap_or(NONE);
                    let edge = s.edge.get(i).copied().unwrap_or(NONE);
                    let n = s.visits.get(i).copied().unwrap_or(0);
                    if n == 0 && !(self.store.bounded() && self.store.exact(child)) {
                        continue;
                    }
                    let Some(&(p, q, _)) = outcomes.get(k) else {
                        break;
                    };
                    k += 1;
                    let mass = self.store.probability(node, edge);
                    debug_assert!((mass - p).abs() < 1e-12);
                    let u = self
                        .store
                        .node(child)
                        .map_or(q, |c| self.store.through(i, c.eval));
                    corrected = corrected.plus_scaled(q, p).plus_scaled(u, -p);
                }
                Some(corrected.scaled(info.count.max(1) as f64))
            }
            ChanceRule::Inclusion | ChanceRule::Ordered if visits > 0 => {
                let floor = self.inclusion_floor(node, outcomes.len());
                let mass: f64 = outcomes.iter().map(|o| o.0.max(floor)).sum();
                let mean = outcomes.iter().fold(G::Utility::zero(), |acc, &(p, v, _)| {
                    acc.plus_scaled(v, p.max(floor) / mass)
                });
                let base = if info.afterstate {
                    info.eval
                } else {
                    G::Utility::zero()
                };
                Some(base.plus_scaled(mean, visits as f64))
            }
            _ => None,
        }
    }

    /// The `tau` at which `sum_k min(1, p_k / tau)` over the outcomes of a chance node equals `valued`, the number of outcomes with a value, or zero once every outcome of positive probability has one. The outcomes are stored by decreasing probability, so the ones that a fair sample surely includes come first.
    fn inclusion_floor(&self, node: u32, valued: usize) -> f64 {
        let len = self.store.node(node).map_or(0, |n| n.len);
        let positive: Vec<f64> = (0..len)
            .map(|e| self.store.probability(node, e))
            .filter(|&p| p > 0.0)
            .collect();
        if valued >= positive.len() {
            return 0.0;
        }
        let mut rest = positive.iter().sum::<f64>();
        for (sure, &p) in positive.iter().enumerate() {
            let floor = rest / (valued - sure) as f64;
            if p < floor || sure + 1 == valued {
                debug_assert!(
                    (positive.iter().map(|p| (p / floor).min(1.0)).sum::<f64>() - valued as f64)
                        .abs()
                        < 1e-6
                );
                return floor;
            }
            rest -= p;
        }
        0.0
    }
}

/// The position in `open` at which the running sum of the probabilities passes `x`.
fn at(open: &[(u32, f64)], mut x: f64) -> usize {
    for (j, &(_, p)) in open.iter().enumerate() {
        if x < p {
            return j;
        }
        x -= p;
    }
    open.len() - 1
}

/// A number in `[0, 1)` hashed from the seed and a node, by the finalizer of `splitmix64`.
fn unit(seed: u64, node: u32) -> f64 {
    let z = seed ^ (u64::from(node) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (crate::rng::mix64(z) >> 11) as f64 / (1_u64 << 53) as f64
}
