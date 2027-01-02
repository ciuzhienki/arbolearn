//! Frozen confidence indices for independent and graph search.

/// The PUCT marginal of giving edge `a` its `(t + 1)`-th unit of a packet: `q + c * prior / (1 + n + t)`, with the factor `c = c_puct * sqrt(1 + sum n)` frozen for the packet.
#[must_use]
pub fn puct_marginal(q: f64, prior: f64, c: f64, n: u32, t: u32) -> f64 {
    puct_marginal_wide(q, prior, c, u64::from(n), t)
}

fn puct_marginal_wide(q: f64, prior: f64, c: f64, n: u64, t: u32) -> f64 {
    q + c * prior / (1.0 + n as f64 + f64::from(t))
}

/// The UCT score for the next unit with frozen `factor = c * sqrt(ln(parent))`. The first visit takes precedence even when the factor is zero.
#[must_use]
pub fn uct_marginal(q: f64, factor: f64, n: u32, t: u32) -> f64 {
    uct_marginal_wide(q, factor, u64::from(n), t)
}

fn uct_marginal_wide(q: f64, factor: f64, n: u64, t: u32) -> f64 {
    if n == 0 && t == 0 {
        f64::INFINITY
    } else {
        q + factor / (n as f64 + f64::from(t)).sqrt()
    }
}

/// A single unit of account for all scores at this parent. Callers
/// supply the logarithm for portable sampled search.
#[derive(Clone, Copy)]
pub(crate) struct Index {
    uct: bool,
    factor: f64,
    scale: f64,
    reduction: f64,
}

impl Index {
    #[inline]
    pub(crate) fn uct(c: f64, log_parent: f64) -> Self {
        // sqrt(ln(u64::MAX)) < 7. For a small c even the largest bonus
        // cannot carry MAX past the overflow midpoint. Otherwise scale
        // both terms by 2^-4 before multiplying.
        let scale = if c > f64::MAX * (f64::EPSILON / 32.) {
            0.0625
        } else {
            1.
        };
        Self {
            uct: true,
            factor: (c * scale) * log_parent.sqrt(),
            scale,
            reduction: 0.,
        }
    }

    #[inline]
    pub(crate) fn puct(c: f64, parent: f64, fpu: f64) -> Self {
        // sqrt(parent) <= 2^32 and sqrt(sum of unit priors) <= 2^16.
        // Choose the common power of two before the FPU subtraction
        // and before multiplying by the exploration factor.
        const UNIT: f64 = 1. / (1_u64 << 34) as f64;
        let scale = if c > f64::MAX * (f64::EPSILON * UNIT / 4.)
            || fpu.abs() > f64::MAX * (f64::EPSILON / 1_048_576.)
        {
            UNIT
        } else {
            1.
        };
        Self {
            uct: false,
            factor: (c * scale) * parent.sqrt(),
            scale,
            reduction: fpu * scale,
        }
    }

    #[inline]
    pub(crate) fn scaled(self, q: f64) -> f64 {
        q * self.scale
    }

    #[inline]
    pub(crate) fn first(self, parent: f64, mass: f64) -> f64 {
        self.scaled(parent) - self.reduction * mass.sqrt()
    }

    /// Score in the common units of `scaled` and `first`.
    #[inline]
    pub(crate) fn score(self, scaled_q: f64, prior: f64, n: u64, t: u32) -> f64 {
        if self.uct {
            uct_marginal_wide(scaled_q, self.factor, n, t)
        } else {
            puct_marginal_wide(scaled_q, prior, self.factor, n, t)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(rule: Index, q: f64, n: u64, t: u32) -> f64 {
        rule.score(rule.scaled(q), 0., n, t)
    }

    #[test]
    fn puct_does_not_overflow_on_first_play_or_on_a_zero_prior() {
        for c in [0., f64::MAX / 4., f64::MAX] {
            for fpu in [f64::MAX, -f64::MAX] {
                let index = Index::puct(c, u64::MAX as f64, fpu);
                let q = index.first(f64::MAX, u32::MAX as f64);
                for prior in [0., 0.25, 1.] {
                    assert!(index.score(q, prior, 0, 0).is_finite());
                    assert!(
                        index
                            .score(index.scaled(-f64::MAX), prior, 1, 0)
                            .is_finite()
                    );
                }
            }
        }
        for c in [0., 1.25, 1e100] {
            let index = Index::puct(c, 11., 0.2);
            let q = 0.5 - 0.2 * 0.75_f64.sqrt();
            let first = index.first(0.5, 0.75);
            for prior in [0., 0.75, 1.] {
                for (n, t) in [(0, 0), (1, 5), (u32::MAX, u32::MAX)] {
                    assert_eq!(
                        index.score(first, prior, u64::from(n), t).to_bits(),
                        puct_marginal(q, prior, c * 11_f64.sqrt(), n, t).to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn common_units_preserve_finite_rankings_with_pending_visits() {
        for c in [0., 1., 1.75, 1e100] {
            for parent in [1_u64, 2, 43, u64::MAX] {
                let log = (parent as f64).ln();
                let rule = Index::uct(c, log);
                for (n, t) in [(0, 0), (0, 1), (7, 23), (u32::MAX, u32::MAX)] {
                    assert_eq!(
                        score(rule, -0.25, u64::from(n), t).to_bits(),
                        uct_marginal(-0.25, c * log.sqrt(), n, t).to_bits()
                    );
                }
            }
        }
        for c in [f64::MAX * (f64::EPSILON / 32.), f64::MAX / 8., f64::MAX] {
            let rule = Index::uct(c, (u64::MAX as f64).ln());
            assert_eq!(score(rule, -f64::MAX, 0, 0), f64::INFINITY);
            let top = score(rule, f64::MAX, 0, 1);
            assert!(top.is_finite());
            assert_eq!(top, score(rule, f64::MAX, 1, 0));
            assert!(top > score(rule, f64::MAX / 2., 0, 2));
            assert!(score(rule, 0., 1, 0) > score(rule, 0., 1, 8));
        }
    }
}
