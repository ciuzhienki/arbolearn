//! The true law supplies scores only after a policy is fixed.

use crate::dynamics::{Law, Policy, TEST, Table, act, evaluate, target};

pub struct Judge {
    law: [Table; TEST],
    best: [f64; TEST],
    outside: [bool; TEST],
}

#[derive(Clone, Copy)]
pub struct Score {
    pub mean: f64,
    pub peak: f64,
    pub outer_mean: f64,
    pub outer_peak: f64,
    pub pos: usize,
    pub outer_pos: usize,
}

impl Judge {
    pub fn new(world: Law) -> Self {
        let law = std::array::from_fn(|j| world.rows(target(j)).map(|r| r.expected()));
        let outside = std::array::from_fn(|j| {
            world.sign == 0. || (target(j) - world.center).abs() >= world.radius
        });
        let best = law.map(|t| evaluate(&t, act(&t)));
        Self { law, best, outside }
    }

    pub fn score(&self, policy: &Policy) -> Score {
        let mut mean = 0.;
        let mut outer_mean = 0.;
        let mut peak = f64::NEG_INFINITY;
        let mut outer_peak = f64::NEG_INFINITY;
        let mut pos = 0;
        let mut outer_pos = 0;
        let mut n = 0;
        for (i, &a) in policy.iter().enumerate() {
            let value = evaluate(&self.law[i], a);
            let regret = self.best[i] - value;
            assert!(regret.is_finite() && regret >= -1e-10);
            mean += value;
            if regret > peak {
                peak = regret;
                pos = i;
            }
            if self.outside[i] {
                outer_mean += value;
                n += 1;
                if regret > outer_peak {
                    outer_peak = regret;
                    outer_pos = i;
                }
            }
        }
        assert!(n > 0);
        Score {
            mean: mean / TEST as f64,
            peak,
            outer_mean: outer_mean / n as f64,
            outer_peak,
            pos,
            outer_pos,
        }
    }
}
