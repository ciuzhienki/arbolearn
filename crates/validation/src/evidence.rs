//! One-sided tests of the mean of bounded paired differences.

// Several scales let both rare large reversals and small consistent gains
// contribute. Stay away from one so even a worst-case loss has a finite log.
const FRACTIONS: [f64; 7] = [
    1. / 64.,
    1. / 32.,
    1. / 16.,
    1. / 8.,
    1. / 4.,
    1. / 2.,
    7. / 8.,
];

/// Each fraction gives a nonnegative product with expected conditional
/// factor at most one under the null. Mix the products with equal weights.
/// See [Waudby-Smith and Ramdas](https://arxiv.org/abs/2010.09686).
pub(super) struct Evidence {
    logs: [f64; FRACTIONS.len()],
    width: f64,
    target: f64,
}

impl Evidence {
    pub(super) fn new(width: f64, margin: f64) -> Self {
        Self {
            logs: [0.; FRACTIONS.len()],
            width,
            target: margin / width,
        }
    }

    pub(super) fn observe(&mut self, delta: f64) {
        if delta == 0. && self.target == 0. {
            return;
        }
        // Normalize first to avoid overflow when width + margin exceeds f64::MAX.
        let x = (delta / self.width - self.target) / (1. + self.target);
        for (log, fraction) in self.logs.iter_mut().zip(FRACTIONS) {
            *log += (fraction * x).ln_1p();
        }
    }

    pub(super) fn log(&self) -> f64 {
        let top = self.logs.into_iter().fold(f64::NEG_INFINITY, f64::max);
        top + (self.logs.into_iter().map(|x| (x - top).exp()).sum::<f64>() / FRACTIONS.len() as f64)
            .ln()
    }

    // If even consecutive maximal gains cannot cross the threshold,
    // no continuation could promote this controller within the budget.
    pub(super) fn best_possible(&self, remaining: usize) -> f64 {
        let n = remaining as f64;
        if n * f64::EPSILON >= 1. {
            // The rounding bound below no longer applies. Keep evaluating.
            return f64::INFINITY;
        }
        let mut best = Self::new(self.width, 0.);
        let mut scale = 1_f64;
        let x = (1. - self.target) / (1. + self.target);
        for ((future, log), f) in best.logs.iter_mut().zip(self.logs).zip(FRACTIONS) {
            let gain = n * (f * x).ln_1p();
            *future = log + gain;
            scale = scale.max(log.abs() + gain);
        }
        // Each sequential sum can exceed the exact forecast by up to
        // gamma_n * scale, where gamma_n = n*u/(1-n*u) <= n*EPSILON
        // and u = EPSILON/2. Use the absolute sum even after cancellation.
        // Allow as much again for computing the forecast. Log-mean-exp
        // preserves a common additive bound. Reserve eight epsilons per
        // term and for the final shift for rounding in both mixtures.
        let padding = 2. * n + 8. * (FRACTIONS.len() + 1) as f64;
        (best.log() + padding * f64::EPSILON * scale).next_up()
    }
}

pub(super) fn log_mixture(deltas: impl Iterator<Item = f64>, width: f64, margin: f64) -> f64 {
    let mut evidence = Evidence::new(width, margin);
    for delta in deltas {
        evidence.observe(delta);
    }
    evidence.log()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fair_coin_has_unit_mean_wealth_and_bounded_false_promotions() {
        const STEPS: u32 = 12;
        let mut mass = 0.;
        let mut rejected = 0;
        for mask in 0..(1_u32 << STEPS) {
            let gains = (0..STEPS).map(|i| if (mask >> i) & 1 == 0 { -1. } else { 1. });
            let score = log_mixture(gains, 1., 0.);
            mass += score.exp();
            rejected += u32::from(score >= 20_f64.ln());
        }
        let paths = 2_f64.powi(STEPS as i32);
        assert!((mass / paths - 1.).abs() < 1e-12);
        assert!(rejected > 0 && f64::from(rejected) / paths <= 0.05);
    }

    #[test]
    fn stable_even_when_product_or_range_plus_margin_overflows() {
        let log = |x: f64| log_mixture(std::iter::repeat_n(x, 100_000), f64::MAX, f64::MAX / 2.);
        let up = log(f64::MAX);
        let down = log(-f64::MAX);
        assert!(up.is_finite() && up > 1_000.);
        assert!(down.is_finite() && down < -1_000.);
        assert_eq!(log(f64::MAX / 2.), 0.);
    }

    #[test]
    fn forecast_covers_sequential_gains_after_losses_and_at_extreme_scales() {
        for (width, target, losses, remaining) in [
            (1., 0., 300, 1_000),
            (f64::MIN_POSITIVE, 0.5, 37, 512),
            (f64::MAX, 0.25, 123, 4_096),
        ] {
            let mut evidence = Evidence::new(width, target * width);
            for _ in 0..losses {
                evidence.observe(-width);
            }
            let ceiling = evidence.best_possible(remaining);
            assert!(ceiling.is_finite());
            for _ in 0..remaining {
                evidence.observe(width);
                assert!(evidence.log() <= ceiling);
            }
        }
    }
}
