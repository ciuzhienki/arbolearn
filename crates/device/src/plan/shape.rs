//! Common layout and validation for host and device root preparation.

use super::*;

#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub actions: usize,
    pub players: usize,
    pub stochastic: bool,
    pub compensated: bool,
    pub state_bytes: usize,
}

impl Shape {
    pub(super) fn validate<F: Precision>(
        self,
        b: usize,
        cfg: Config,
    ) -> Result<(u32, f64, f64), Error> {
        let (rule, c, fpu) = match cfg.rule {
            Rule::Tracking => (0, 0.0, 0.0),
            Rule::Uct { c } => (1, c, 0.0),
            Rule::Puct { c, fpu } => (2, c, fpu),
        };
        if c < 0.0
            || !F::round(c).is_finite()
            || !F::round(fpu).is_finite()
            || !F::round(cfg.gumbel_scale).is_finite()
            || cfg.gumbel_scale < 0.0
            || !(0.0..=1.).contains(&cfg.trace_decay)
            || cfg.max_depth == Some(0)
            || cfg.budget >= i32::MAX as u32
            || matches!(cfg.root, Some(RootPolicy::Halving { candidates: 0 }))
            || (cfg.root == Some(RootPolicy::Interior)
                && (cfg.gumbel_scale != 0.0 || cfg.reconsider))
        {
            return Err(Error::Config);
        }
        let (a, p) = (self.actions, self.players);
        if b == 0 || a == 0 || p == 0 {
            return Err(Error::Dimensions);
        }
        let ap = size(a, p)?;
        size(b, 6 + 2 * a)?;
        size(b, 3 + 2 * a + 2 * p + ap)?;
        Ok((rule, c, fpu))
    }
}
