//! Host preparation. Only root-sized inputs and outputs cross the device boundary.
//! All buffers use a plane per field with adjacent batch rows for coalesced access.

use crate::table::PackedTable;
use crate::{Config, Error, Root, RootPolicy, Rule, Transform, results::Output, table::size};
use arbolearn::alloc::halving_phases;
use arbolearn::rng::Rng;

pub(crate) const ROLLOUT_SEED: usize = 11;
pub(crate) const PARENTS: usize = ROLLOUT_SEED + 1;
pub(crate) const HEADER: usize = PARENTS + 1;
pub(crate) struct Plan {
    pub params: Vec<u32>,
    pub reals: Vec<f64>,
    pub nodes: usize,
    pub tree: usize,
    pub data: usize,
    pub result: usize,
    pub scores: usize,
    pub root_only: bool,
    // One callback round can install one edge per row.
    pub rounds: usize,
}

#[derive(Clone)]
struct Start {
    state: usize,
    budget: u32,
    offset: usize,
    slots: usize,
    width: usize,
    candidates: std::ops::Range<usize>,
    cuts: std::ops::Range<usize>,
}

// Allocate once for all host rows. Equal successive schedules share their cut points.
struct Inputs {
    prior: Vec<f64>,
    masked: bool,
    index: bool,
    noise: Vec<f64>,
    // Only the shortlisted slots, in their first-round order.
    candidates: Vec<u32>,
    cuts: Vec<(u32, u32)>,
    last: Option<(usize, u32, usize)>,
    order: Vec<usize>,
    perturbed: Vec<f64>,
}

impl Inputs {
    fn new(n: usize, actions: usize, noisy: bool, masked: bool, index: bool) -> Self {
        Self {
            prior: Vec::with_capacity(if masked { n } else { actions }),
            masked,
            index,
            noise: Vec::with_capacity(if noisy { n } else { 0 }),
            candidates: Vec::new(),
            cuts: Vec::new(),
            last: None,
            order: Vec::new(),
            perturbed: Vec::new(),
        }
    }

    fn schedule(&mut self, width: usize, budget: u32) -> std::ops::Range<usize> {
        let start = if let Some((n, b, index)) = self.last
            && (width, budget) == (n, b)
        {
            index
        } else {
            let index = self.cuts.len();
            self.cuts.extend(phases(width, budget));
            self.last = Some((width, budget, index));
            index
        };
        start..self.cuts.len()
    }
}

pub(crate) fn phases(width: usize, budget: u32) -> Vec<(u32, u32)> {
    let mut cuts = Vec::new();
    let mut before = 0;
    let mut used = 0;
    let mut count = width;
    for (n, quota) in halving_phases(width as u32, budget) {
        if n < count {
            cuts.push((used, n as u32));
            count = n;
        }
        used += (quota - before) * n as u32;
        before = quota;
    }
    cuts
}

mod repeated;
pub(crate) use repeated::{Group, Rows};
mod shape;
mod start;
pub(crate) use shape::Shape;
#[cfg(any(test, feature = "cuda"))]
mod live;
use start::start;
pub(crate) use start::{Precision, append_prior};

// Reserve space at the batch ceiling, then resolve each decision at its own clipped budget.
fn shortlist_width(root: Option<RootPolicy>, budget: u32) -> Option<usize> {
    match root.unwrap_or_else(|| RootPolicy::adaptive(budget)) {
        RootPolicy::Halving { candidates } => Some(candidates as usize),
        RootPolicy::Interior => None,
    }
}

fn capacity(actions: usize, width: usize, budget: u32, depth: u32) -> usize {
    let limit = budget as usize;
    if limit == 0 || width == 0 {
        return 1;
    }
    if actions == 1 {
        return 1 + limit.min(depth as usize);
    }
    let mut level = width;
    let mut count = width;
    for _ in 1..depth {
        if count >= limit {
            break;
        }
        level = level.saturating_mul(actions);
        count = count.saturating_add(level);
    }
    1 + count.min(limit)
}

// Prepare random draws, masks and validation once in caller order before assigning CPU work.
struct Batch {
    shape: Shape,
    single: bool,
    cfg: Config,
    rule: u32,
    c: f64,
    fpu: f64,
    starts: Vec<Start>,
    root_only: bool,
    inputs: Inputs,
}

impl Batch {
    fn new<F: Precision>(
        table: &PackedTable<F>,
        roots: &[Root],
        cfg: Config,
    ) -> Result<Self, Error> {
        let b = roots.len();
        let shape = Shape {
            actions: table.actions,
            players: table.players,
            stochastic: table.stochastic,
            compensated: table.compensated,
            state_bytes: table.state_bytes,
        };
        let (rule, c, fpu) = shape.validate::<F>(b, cfg)?;
        let a = table.actions;
        let noisy = cfg.gumbel_scale > 0.;
        let masked = roots.iter().any(|r| !r.exclude.is_empty());
        // Limit index metadata to the size of this batch. Narrow rows need little sorting.
        let index = !masked && !noisy && table.states <= b && a >= 16;
        let mut inputs = Inputs::new(size(b, a)?, a, noisy, masked, index);
        let mut rng = Rng::new(cfg.seed);
        // Only share a schedule for identical unmodified roots. Each tree still gets its own visits. No noisy call can change the order of random draws.
        let mut cache = if !noisy && table.states < b {
            vec![usize::MAX; table.states]
        } else {
            Vec::new()
        };
        let mut starts: Vec<Start> = Vec::with_capacity(b);
        for (row, root) in roots.iter().enumerate() {
            if root.budget.is_none()
                && root.exclude.is_empty()
                && let Some(index) = cache.get_mut(root.state)
            {
                if let Some(previous) = starts.get(*index) {
                    starts.push(previous.clone());
                    continue;
                }
                *index = row;
            }
            let mut lane = root.seed.map(Rng::new);
            starts.push(start(
                table,
                root,
                row,
                cfg,
                lane.as_mut().unwrap_or(&mut rng),
                &mut inputs,
            )?);
        }
        Ok(Self {
            shape,
            single: F::SINGLE,
            cfg,
            rule,
            c,
            fpu,
            // Every block of a forest must agree on which storage to keep, even if some rows have a smaller budget.
            root_only: cfg.max_depth == Some(1) || starts.iter().all(|s| s.budget <= 1),
            starts,
            inputs,
        })
    }

    // Start offsets and lengths refer to the checked buffers of this batch.
    #[allow(clippy::indexing_slicing)]
    fn pack(&self, starts: &[Start]) -> Result<Plan, Error> {
        let Self {
            shape: table,
            single,
            cfg,
            rule,
            c,
            fpu,
            ..
        } = *self;
        let a = table.actions;
        let p = table.players;
        let b = starts.len();
        let result = size(b, 6 + 2 * a)?;
        let scores = size(b, 3 + 2 * a + 2 * p + a * p)?;
        let steps = starts.iter().map(|s| s.budget).max().unwrap_or(0);
        let depth = cfg.max_depth.unwrap_or(steps).min(steps);
        let levels = starts.iter().map(|s| s.cuts.len()).max().unwrap_or(0);
        let compensated = table.compensated && !table.stochastic && depth > 1;
        let planes = 1 + (3 + usize::from(compensated)) * p;
        let layout = blocks::Layout::new(starts, table, depth, planes, single)?;
        let n = layout.nodes;
        // A horizon leaf has a value and incoming statistics but no outgoing links, priors, or reusable state. A split arena also has a cursor per row. Descent checks the horizon.
        let parents = layout.parents;
        let edges = size(parents, a)?;
        let cursors = if parents < n && depth > 1 { b } else { 0 };
        let tree = size(1, size(n, 6)? + edges + cursors)?;
        let data = size(1, size(n, planes)? + edges)?;
        let ranks = starts.iter().map(|s| s.candidates.len()).max().unwrap_or(0);
        let mut params = Vec::with_capacity(
            HEADER + size(b, 3 + ranks + 2 * levels + usize::from(layout.tails))?,
        );
        params.extend([
            b as u32,
            a as u32,
            p as u32,
            n as u32,
            depth,
            rule,
            // Keep the scalar header and all per-row offsets independent of the policy.
            u32::from(cfg.transform == Transform::Standardized)
                | (u32::from(cfg.reconsider) << 1)
                | (u32::from(cfg.gumbel_scale > 0.) << 2)
                | (u32::from(compensated) << 3)
                | (u32::from(table.stochastic) << 4)
                | (u32::from(single) << 5),
            cfg.root_scale_limit
                .map_or(u32::MAX, std::num::NonZeroU32::get),
            levels as u32,
            layout.common as u32,
            n as u32, // Keep each private tail intact until projection storage splits it.
            cfg.rollout_seed,
            parents as u32,
        ]);
        params.extend(starts.iter().map(|s| s.state as u32));
        params.extend(starts.iter().map(|s| s.budget));
        params.extend(starts.iter().map(|s| s.candidates.len() as u32));
        let inputs = &self.inputs;
        // Optional planes are independent. Noise always comes first so the kernel does not need to inspect the mask for every comparison.
        let planes = usize::from(inputs.masked) + usize::from(!inputs.noise.is_empty());
        let mut reals = Vec::with_capacity(3 + planes * b * a);
        reals.extend([c, fpu, cfg.trace_decay]);
        if !inputs.noise.is_empty() {
            for i in 0..a {
                reals.extend(starts.iter().map(|s| inputs.noise[s.offset + i]));
            }
        }
        if inputs.masked {
            for i in 0..a {
                reals.extend(starts.iter().map(|s| inputs.prior[s.offset + i]));
            }
        }
        for i in 0..levels {
            params.extend(
                starts
                    .iter()
                    .map(|s| inputs.cuts[s.cuts.clone()].get(i).map_or(u32::MAX, |c| c.0)),
            );
            params.extend(
                starts
                    .iter()
                    .map(|s| inputs.cuts[s.cuts.clone()].get(i).map_or(0, |c| c.1)),
            );
        }
        for i in 0..ranks {
            params.extend(starts.iter().map(|s| {
                inputs.candidates[s.candidates.clone()]
                    .get(i)
                    .copied()
                    .unwrap_or(0)
            }));
        }
        layout.append_offsets(starts, &mut params);
        Ok(Plan {
            params,
            reals,
            nodes: n,
            tree,
            data,
            result,
            scores,
            root_only: self.root_only,
            rounds: starts.iter().map(|s| s.slots - 1).max().unwrap_or(0),
        })
    }
}

mod blocks;

impl Plan {
    /// Number of nodes with storage for outgoing edges and model states.
    #[allow(clippy::indexing_slicing)]
    pub(crate) fn parents(&self) -> usize {
        self.params[PARENTS] as usize
    }

    pub(crate) fn common(&self) -> usize {
        self.params.get(9).copied().unwrap_or_default() as usize
    }

    /// Preserve seeds and original row order across the CPU blocks of a single batched callback.
    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn blocks(
        table: &PackedTable<impl Precision>,
        roots: &[Root],
        cfg: Config,
        width: usize,
    ) -> Result<Vec<Self>, Error> {
        Batch::new(table, roots, cfg)?.blocks(width)
    }

    #[cfg(any(feature = "cuda", test))]
    pub fn new(
        table: &PackedTable<impl Precision>,
        roots: &[Root],
        cfg: Config,
    ) -> Result<Self, Error> {
        let batch = Batch::new(table, roots, cfg)?;
        batch.pack(&batch.starts)
    }
}

pub(crate) fn at_offset(error: Error, offset: usize) -> Error {
    match error {
        Error::Root { row } => Error::Root { row: offset + row },
        Error::Transition { row } => Error::Transition { row: offset + row },
        Error::Numerical { row } => Error::Numerical { row: offset + row },
        other => other,
    }
}

// Validate and draw once in caller order. Keep just the current packed plan and search workspace live while collecting independent blocks.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn chunks<T>(
    table: &PackedTable<impl Precision>,
    roots: &[Root],
    config: Config,
    limit: usize,
    allocate: impl FnOnce() -> Result<T, Error>,
    mut solve: impl FnMut(&mut T, Plan, usize, usize) -> Result<(), Error>,
) -> Result<T, Error> {
    if limit == 0 {
        return Err(Error::Config);
    }
    let batch = Batch::new(table, roots, config)?;
    let mut output = allocate()?;
    for (i, starts) in batch.starts.chunks(limit).enumerate() {
        let offset = i * limit;
        solve(&mut output, batch.pack(starts)?, offset, starts.len())
            .map_err(|error| at_offset(error, offset))?;
    }
    Ok(output)
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn bounded<T: Output>(
    table: &PackedTable<impl Precision>,
    roots: &[Root],
    config: Config,
    limit: usize,
    mut solve: impl FnMut(Plan, usize, usize) -> Result<T, Error>,
) -> Result<T, Error> {
    if limit >= roots.len() && limit != 0 {
        return solve(Plan::new(table, roots, config)?, 0, roots.len());
    }
    chunks(
        table,
        roots,
        config,
        limit,
        || Ok(T::allocate(roots.len(), table.actions, table.players)),
        |result, plan, offset, rows| {
            result.append_group(solve(plan, offset, rows)?);
            Ok(())
        },
    )
}

// Pack exactly the same rows as a bounded launch, without allocating a tree.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn largest(
    table: &PackedTable<impl Precision>,
    roots: &[Root],
    config: Config,
    limit: usize,
    bytes: impl Fn(&mut Plan, usize) -> Result<usize, Error>,
) -> Result<usize, Error> {
    chunks(
        table,
        roots,
        config,
        limit,
        || Ok(0),
        |peak, mut plan, _, rows| {
            *peak = (*peak).max(bytes(&mut plan, rows)?);
            Ok(())
        },
    )
}

mod host;
pub(crate) use host::{CPU_ROWS, cpu, cpu_blocks};

#[cfg(test)]
mod tests;
