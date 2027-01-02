//! Physical node coordinates shared by all CPU and CUDA search paths.
//! Interleave the prefix guaranteed to fit every lane. After that prefix
//! each root owns one private range, even when it has no remaining visits.

use super::{Error, Start, size};

pub(super) struct Layout {
    pub nodes: usize,
    pub parents: usize,
    pub common: usize,
    pub tails: bool,
    partition: Option<Partition>,
}

// Each row has the same interleaved parent prefix. The remaining
// leaf capacities can differ, even for roots with the same budget.
#[derive(Clone, Copy)]
struct Partition {
    parents: usize,
    actions: usize,
    depth: u32,
}

impl Partition {
    fn slots(self, s: &Start) -> usize {
        // Reaching the horizon requires at least depth - 1 earlier
        // expansions. Independently, the full last level has at most
        // width * actions^(depth - 1) leaves. A single deep path might
        // leave many parent slots empty, so reserve both bounds.
        let level = s
            .width
            .saturating_mul(self.actions.saturating_pow(self.depth - 1));
        let leaves = level.min(s.budget.saturating_sub(self.depth - 1) as usize);
        self.parents.saturating_add(leaves)
    }
}

impl Layout {
    pub fn new(
        starts: &[Start],
        shape: super::Shape,
        depth: u32,
        planes: usize,
        single: bool,
    ) -> Result<Self, Error> {
        let actions = shape.actions;
        let mut common = usize::MAX;
        let mut total = 0usize;
        let mut steps = 0;
        for s in starts {
            common = common.min(s.slots);
            steps = steps.max(s.budget);
            total = total.checked_add(s.slots).ok_or(Error::Dimensions)?;
        }
        let rows = starts.len();
        if rows == 0 || common == 0 {
            return Err(Error::Dimensions);
        }
        let nodes = size(total, 1)?;
        let dense = Self {
            nodes,
            parents: if depth <= 1 { rows } else { nodes },
            common,
            tails: common * rows < nodes,
            partition: None,
        };
        if depth <= 1 || depth >= steps {
            return Ok(dense);
        }

        let mut width = 1;
        for s in starts {
            width = width.max(super::capacity(actions, s.width, s.budget, depth - 1));
            if width >= nodes.div_ceil(rows) {
                return Ok(dense);
            }
        }
        let split = Partition {
            parents: width,
            actions,
            depth,
        };
        let parents = width * rows;
        let mut common = usize::MAX;
        let mut total = 0usize;
        for s in starts {
            let slots = split.slots(s);
            debug_assert!(slots >= s.slots);
            common = common.min(slots);
            total = total.saturating_add(slots);
        }
        // Compare the whole allocation. A narrow tree can benefit
        // from some extra node padding when its recurrent states are
        // wide. Charge one temporary state per cooperative CUDA row,
        // even for drivers that reuse an existing output buffer.
        let Ok(count) = size(total, 1) else {
            return Ok(dense);
        };
        let Ok(links) = size(parents, actions) else {
            return Ok(dense);
        };
        if size(count, 6)
            .and_then(|x| size(1, x + links + rows))
            .is_err()
            || size(count, planes)
                .and_then(|x| size(1, x + links))
                .is_err()
        {
            return Ok(dense);
        }
        let real = if single { 4u128 } else { 8u128 };
        let state = shape.state_bytes as u128;
        let saved = (nodes - parents) as u128 * (actions as u128 * (4 + real) + state);
        let padding = (count - nodes) as u128 * (24 + planes as u128 * real);
        if saved <= padding + rows as u128 * (4 + state) {
            return Ok(dense);
        }
        Ok(Self {
            nodes: count,
            parents,
            common,
            tails: common * rows < count,
            partition: Some(split),
        })
    }

    // Only mixed batches need this plane. Copy the offsets into the roots'
    // unused parent fields during initialization, so retaining the tree only
    // requires its fixed-size header.
    pub fn append_offsets(&self, starts: &[Start], params: &mut Vec<u32>) {
        if self.tails {
            let mut offset = self.common * starts.len();
            for s in starts {
                params.push(offset as u32);
                let slots = self.partition.map_or(s.slots, |part| part.slots(s));
                offset += slots - self.common;
            }
            debug_assert_eq!(offset, self.nodes);
        }
    }
}

impl super::Plan {
    // A projection at a physical node index lives at that same index in
    // the cache. With different budgets, lay out the cached part of EVERY
    // private tail before the uncached parts. No per-edge lookup or bitmap.
    // Only a validated latent network can request this extra partition.
    #[allow(clippy::indexing_slicing)]
    pub(crate) fn reserve_projections(
        &mut self,
        limit: usize,
        width: usize,
        rows: usize,
        depth: Option<u32>,
    ) -> usize {
        if limit == 0 {
            return 0;
        }
        debug_assert_eq!(self.params[0] as usize, rows);
        debug_assert_eq!(self.params[10] as usize, self.nodes);
        let common = self.common();
        let prefix = common * rows;
        let limit = if depth == Some(1) {
            1
        } else if self.parents() < self.nodes {
            limit.min(self.parents() / rows)
        } else {
            limit
        };
        let dense = prefix == self.nodes;
        if dense && common <= 2 {
            return 0;
        }
        if dense || limit <= common {
            // The last leaf in a full uniform tree cannot have children.
            let entries = rows * limit.min(common - usize::from(dense));
            return if size(width, rows + entries).is_ok() {
                entries
            } else {
                0
            };
        }

        let extra = limit - common;
        let base = self.params.len() - rows;
        let starts = &self.params[base..];
        let lengths = starts
            .iter()
            .zip(starts.iter().copied().skip(1).chain([self.nodes as u32]))
            .map(|(&a, b)| (b - a) as usize);
        let count = prefix + lengths.map(|len| len.min(extra)).sum::<usize>();
        if size(width, rows + count).is_err() {
            return 0;
        }
        if count == self.nodes {
            return count;
        }
        // At least one row reaches beyond the limit, so limit < nodes.
        // If the extra offset plane would overflow, keep the shared prefix.
        if size(1, self.params.len() + rows).is_err()
            || self.params.try_reserve_exact(rows).is_err()
        {
            return prefix;
        }
        self.params[10] = limit as u32;
        let mut cached = prefix;
        let mut uncached = count;
        for i in base..base + rows {
            let end = if i + 1 < base + rows {
                self.params[i + 1] as usize
            } else {
                self.nodes
            };
            let len = end - self.params[i] as usize;
            self.params[i] = uncached as u32;
            self.params.push(cached as u32);
            cached += len.min(extra);
            uncached += len.saturating_sub(extra);
        }
        debug_assert_eq!((cached, uncached), (count, self.nodes));
        count
    }
}
