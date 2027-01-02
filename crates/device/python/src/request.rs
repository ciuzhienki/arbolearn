//! Decode the Python search arguments once before releasing the GIL.

use arbolearn_device::{Config, Root, RootPolicy, Rule, Transform};
use pyo3::{exceptions::PyValueError, prelude::*};

type Options = (
    u32,
    Option<u32>,
    Option<u32>,
    String,
    f64,
    f64,
    (String, Option<u32>),
    f64,
    u64,
    bool,
    f64,
    bool,
);
pub(super) type Request = (
    Vec<usize>,
    Options,
    Option<Vec<u32>>,
    Option<Vec<Vec<bool>>>,
    Option<Vec<u64>>,
);

fn config(options: Options) -> PyResult<Config> {
    let (
        budget,
        max_depth,
        candidates,
        rule,
        c,
        fpu,
        (transform, root_scale_limit),
        gumbel_scale,
        seed,
        search_single_action,
        trace_decay,
        reconsider,
    ) = options;
    if !c.is_finite() || c < 0.0 || !fpu.is_finite() {
        return Err(PyValueError::new_err("invalid exploration parameters"));
    }
    let rule = match rule.as_str() {
        "tracking" => Rule::Tracking,
        "uct" => Rule::Uct { c },
        "puct" => Rule::Puct { c, fpu },
        _ => return Err(PyValueError::new_err("unknown allocation rule")),
    };
    let root_scale_limit = root_scale_limit
        .map(|n| {
            std::num::NonZeroU32::new(n)
                .ok_or_else(|| PyValueError::new_err("expected a positive root scale limit"))
        })
        .transpose()?;
    let transform = match transform.as_str() {
        "standardized" => Transform::Standardized,
        "gumbel" => Transform::Gumbel,
        _ => return Err(PyValueError::new_err("unknown value transform")),
    };
    let root = candidates.map(RootPolicy::from_candidates);
    Ok(Config {
        budget,
        max_depth,
        rule,
        root,
        transform,
        root_scale_limit,
        gumbel_scale,
        seed,
        search_single_action,
        trace_decay,
        reconsider,
        // Python callbacks manage their own simulations.
        rollout_seed: 0,
    })
}

pub(super) fn prepare(width: usize, request: Request) -> PyResult<(Vec<Root>, Config)> {
    let (states, options, budgets, exclude, seeds) = request;
    let config = config(options)?;
    let mut roots: Vec<_> = states.into_iter().map(Root::new).collect();
    if let Some(counts) = budgets {
        if counts.len() != roots.len() {
            return Err(PyValueError::new_err("expected one budget per state"));
        }
        for (root, count) in roots.iter_mut().zip(counts) {
            root.budget = Some(count);
        }
    }
    if let Some(seeds) = seeds {
        if seeds.len() != roots.len() {
            return Err(PyValueError::new_err("expected one seed per state"));
        }
        for (root, seed) in roots.iter_mut().zip(seeds) {
            root.seed = Some(seed);
        }
    }
    if let Some(masks) = exclude {
        if masks.len() != roots.len() || masks.iter().any(|mask| mask.len() != width) {
            return Err(PyValueError::new_err(
                "expected a [batch, actions] exclusion mask",
            ));
        }
        for (root, mask) in roots.iter_mut().zip(masks) {
            root.exclude = mask
                .into_iter()
                .enumerate()
                .filter_map(|(i, b)| b.then_some(i))
                .collect();
        }
    }
    Ok((roots, config))
}

pub(super) struct Batch<'a> {
    pub roots: &'a [Root],
    pub config: Config,
    pub limit: Option<usize>,
}

impl<'a> Batch<'a> {
    pub fn cpu(self) -> Result<(&'a [Root], Config), arbolearn_device::Error> {
        if self.limit.is_some() {
            return Err(arbolearn_device::Error::Config);
        }
        Ok((self.roots, self.config))
    }
}
