//! Build the first round from the fixed priors or from a row-specific mask and draw.

use super::*;
use crate::table::shortlist;

// Prepare a root in the same arithmetic as the visit loop. Draw in a shared random stream before converting the noise plane to the requested precision.
pub trait Precision: Copy + Send + Sync + Into<f64> {
    const SINGLE: bool;
    fn parameters(values: Vec<f64>) -> Vec<Self>;
    fn round(x: f64) -> f64;
    fn rank(prior: f64, noise: f64) -> f64;
}

impl Precision for f64 {
    const SINGLE: bool = false;
    fn parameters(values: Vec<f64>) -> Vec<Self> {
        values
    }

    fn round(x: f64) -> f64 {
        x
    }

    fn rank(prior: f64, noise: f64) -> f64 {
        prior.ln() + noise
    }
}

impl Precision for f32 {
    const SINGLE: bool = true;
    fn parameters(values: Vec<f64>) -> Vec<Self> {
        values.into_iter().map(|v| v as f32).collect()
    }

    fn round(x: f64) -> f64 {
        f64::from(x as f32)
    }

    fn rank(prior: f64, noise: f64) -> f64 {
        f64::from((prior as f32).ln() + noise as f32)
    }
}

// The caller has checked the state, actor, and excluded slots. Keep the same fallback for masks that remove all positive mass when reading a tree after the initial model or its handles have been released.
#[allow(clippy::indexing_slicing)]
pub(crate) fn append_prior<F: Precision>(
    table: &PackedTable<F>,
    root: &Root,
    chance: bool,
    dst: &mut Vec<f64>,
) -> usize {
    let begin = dst.len();
    dst.extend(table.priors(root.state));
    let prior = &mut dst[begin..];
    let mut changed = false;
    for &i in &root.exclude {
        changed |= prior[i] > 0.0;
        prior[i] = -1.0;
    }
    let mut support = prior.iter().filter(|&&w| w >= 0.0).count();
    let mass: f64 = prior.iter().filter(|&&w| w > 0.0).sum();
    if chance && mass == 0.0 {
        prior.fill(-1.0);
        support = 0;
    } else if support > 0 && (mass == 0. || (chance && changed)) {
        for w in prior.iter_mut().filter(|w| **w >= 0.0) {
            if mass == 0.0 {
                *w = F::round(1.0 / support as f64);
            } else {
                *w = F::round(*w / mass);
            }
        }
    }
    support
}

impl Inputs {
    // The root's state and exclusions are valid. Keep one scratch row when no per-root values need uploading.
    #[allow(clippy::indexing_slicing)]
    fn prepare<F: Precision>(
        &mut self,
        table: &PackedTable<F>,
        root: &Root,
        chance: bool,
        n: Option<usize>,
        scale: f64,
        rng: &mut Rng,
    ) -> Result<(usize, usize), Error> {
        let a = table.actions;
        // When both planes are present, they advance in lockstep.
        let offset = if self.masked {
            self.prior.len()
        } else {
            self.prior.clear();
            self.noise.len()
        };
        let begin = self.prior.len();
        let support = append_prior(table, root, chance, &mut self.prior);
        let prior = &self.prior[begin..];
        let noisy = scale > 0.0;
        if noisy {
            self.noise.resize(offset + a, 0.);
            let row = &mut self.noise[offset..];
            noise::<F>(rng, row, scale)?;
        }
        if let Some(n) = n {
            let order = &mut self.order;
            order.clear();
            order.extend((0..a).filter(|&i| prior[i] > 0.0));
            if noisy {
                let scores = &mut self.perturbed;
                scores.resize(a, 0.);
                for &i in order.iter() {
                    scores[i] = F::rank(prior[i], self.noise[offset + i]);
                }
                shortlist(order, n, |i, j| {
                    scores[j]
                        .total_cmp(&scores[i])
                        .then_with(|| prior[j].total_cmp(&prior[i]))
                });
            } else {
                shortlist(order, n, |i, j| prior[j].total_cmp(&prior[i]));
            }
            self.candidates.extend(order.iter().map(|&a| a as u32));
        }
        Ok((offset, support))
    }
}

// All indices here address validated model rows or fixed-width vectors allocated just above the loop.
#[allow(clippy::indexing_slicing)]
pub(super) fn start(
    table: &PackedTable<impl Precision>,
    root: &Root,
    row: usize,
    cfg: Config,
    rng: &mut Rng,
    inputs: &mut Inputs,
) -> Result<Start, Error> {
    let state = root.state;
    let a = table.actions;
    if state >= table.states || root.exclude.iter().any(|&slot| slot >= a) {
        return Err(Error::Root { row });
    }
    let chance = table.index[state * (a + 2) + 1] != 0;
    let limit = root.budget.unwrap_or(cfg.budget).min(cfg.budget);
    let n = if chance {
        None
    } else {
        shortlist_width(cfg.root, limit)
    };
    let first = inputs.candidates.len();
    let (offset, support) = if inputs.index
        && let Some(n) = n
    {
        (
            0,
            table.append_ranked(state, n, &mut inputs.order, &mut inputs.candidates),
        )
    } else {
        inputs.prepare(table, root, chance, n, cfg.gumbel_scale, rng)?
    };
    let budget = if support > 1 || (support == 1 && (chance || cfg.search_single_action)) {
        limit
    } else {
        0
    };
    let width = if n.is_some() {
        inputs.candidates.len() - first
    } else {
        support
    };
    let cuts = if n.is_some() && width > 0 {
        inputs.schedule(width, budget)
    } else {
        0..0
    };
    Ok(Start {
        state,
        budget,
        offset,
        // A row cannot reach a depth greater than its own budget, even when another row sets a larger common kernel horizon.
        width,
        slots: capacity(
            a,
            width,
            budget,
            cfg.max_depth.unwrap_or(budget).min(budget),
        ),
        candidates: first..inputs.candidates.len(),
        cuts,
    })
}

pub(super) fn noise<F: Precision>(rng: &mut Rng, row: &mut [f64], scale: f64) -> Result<(), Error> {
    rng.fill_gumbel(row);
    if scale != 1.0 || F::SINGLE {
        for x in row {
            *x = F::round(*x * scale);
            if !x.is_finite() {
                return Err(Error::Config);
            }
        }
    }
    Ok(())
}
