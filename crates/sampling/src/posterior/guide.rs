//! A static inverse CDF for a batch of integer draws.

pub(super) struct Guide {
    shift: u32,
    starts: Vec<usize>,
}

impl Guide {
    // Put a bucket boundary at every multiple of `h = 2^shift`. Use up to twice as many buckets as slots. When `h > 1`, `h * n < 2 * mass`.
    pub(super) fn new(ends: &[u128]) -> Self {
        let mass = ends.last().copied().unwrap_or(0);
        let bits = 128 - mass.saturating_sub(1).leading_zeros();
        // Even a singleton spanning the full word needs a shift below 128.
        let log = (ends.len().max(2) - 1).ilog2() + 1;
        let shift = bits.saturating_sub(log);
        let size = |end: u128| match end {
            0 => 0,
            _ => ((end - 1) >> shift) as usize + 1,
        };
        let mut starts = Vec::with_capacity(size(mass) + 1);
        for (i, &end) in ends.iter().enumerate() {
            // Each boundary strictly below this end now has an owner.
            starts.resize(size(end), i);
        }
        starts.push(ends.len());
        Self { shift, starts }
    }

    // Search at most the slots between two consecutive guide entries.
    // A plateau can be long, so bound the worst case by binary search.
    pub(super) fn select(&self, ends: &[u128], rank: u128) -> Option<usize> {
        if rank >= *ends.last()? {
            return None;
        }
        let bucket = (rank >> self.shift) as usize;
        let first = *self.starts.get(bucket)?;
        if rank < *ends.get(first)? {
            return Some(first);
        }
        // The next guide entry can itself be the answer.
        let last = *self.starts.get(bucket + 1)?;
        let inner = ends.get(first + 1..last)?;
        Some(first + 1 + inner.partition_point(|&end| end <= rank))
    }
}
