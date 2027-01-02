//! Reserve the largest legal tree for each device-supplied root.
//! The kernel fills ranks and cut points from the actual legal moves.

use super::*;

impl Plan {
    pub(crate) fn live<F: Precision>(
        shape: Shape,
        rows: usize,
        cfg: Config,
    ) -> Result<Self, Error> {
        let (rule, c, fpu) = shape.validate::<F>(rows, cfg)?;
        let a = shape.actions;
        let budget = cfg.budget;
        let ranks = a.min(shortlist_width(cfg.root, budget).unwrap_or(0));
        let width = if shape.stochastic || ranks == 0 {
            a
        } else {
            ranks
        };
        let depth = cfg.max_depth.unwrap_or(budget).min(budget);
        let slots = capacity(a, width, budget, depth);
        size(rows, slots)?;
        // An incomplete final round can need a last cut, even when all competitors are eliminated before the nominal last phase.
        let levels = if ranks < 2 {
            0
        } else {
            ranks.ilog2() as usize + 1
        };
        size(rows, 3 + ranks + 2 * levels)?;
        let noisy = cfg.gumbel_scale > 0.;
        let mut inputs = Inputs::new(size(rows, a)?, a, noisy, false, false);
        inputs.candidates.resize(ranks, 0);
        inputs.cuts.resize(levels, (u32::MAX, 0));
        if noisy {
            inputs.noise.resize(rows * a, 0.);
            let mut rng = Rng::new(cfg.seed);
            for lane in inputs.noise.chunks_exact_mut(a) {
                start::noise::<F>(&mut rng, lane, cfg.gumbel_scale)?;
            }
        }
        let starts = (0..rows)
            .map(|row| Start {
                state: row,
                budget,
                offset: row * a,
                slots,
                width,
                candidates: 0..ranks,
                cuts: 0..levels,
            })
            .collect();
        let batch = Batch {
            shape,
            single: F::SINGLE,
            cfg,
            rule,
            c,
            fpu,
            starts,
            root_only: depth <= 1,
            inputs,
        };
        batch.pack(&batch.starts)
    }
}
