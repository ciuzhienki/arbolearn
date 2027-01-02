//! Invert a uniform integer without changing ranks on boundary ties.

pub struct Guide {
    shift: u32,
    starts: Vec<usize>,
}

impl Guide {
    pub fn new(ends: &[u128]) -> Self {
        let mass = ends.last().copied().unwrap_or(0);
        // At least two possible buckets keep the shift below 128.
        let bits = 128 - mass.saturating_sub(1).leading_zeros();
        let log = (ends.len().max(2) - 1).ilog2() + 1;
        let shift = bits.saturating_sub(log);
        let size = |end: u128| {
            if end == 0 {
                0
            } else {
                ((end - 1) >> shift) as usize + 1
            }
        };
        let mut starts = Vec::with_capacity(size(mass) + 1);
        for (i, &end) in ends.iter().enumerate() {
            // Fill the new bucket starts strictly below this end.
            starts.resize(size(end), i);
        }
        starts.push(ends.len());
        Self { shift, starts }
    }

    pub fn select(&self, ends: &[u128], rank: u128) -> usize {
        let bucket = (rank >> self.shift) as usize;
        invert(ends, rank, &self.starts, bucket)
    }

    pub fn bytes(&self) -> usize {
        size_of::<Self>() + self.starts.capacity() * size_of::<usize>()
    }

    #[cfg(test)]
    pub fn lower(&self, rank: u128) -> usize {
        self.starts[(rank >> self.shift) as usize]
    }
}

#[inline]
fn invert(ends: &[u128], rank: u128, starts: &[usize], bucket: usize) -> usize {
    let first = starts[bucket];
    if rank < ends[first] {
        return first;
    }
    // The next guide entry can itself be the answer.
    let last = starts[bucket + 1];
    first + 1 + ends[first + 1..last].partition_point(|&end| end <= rank)
}

// For arbitrary uniform prefixes, including queries conditioned on a hit.
pub struct Bands {
    bands: Vec<(u32, usize)>,
    starts: Vec<usize>,
}

impl Bands {
    pub fn new(ends: &[u128]) -> Self {
        let mass = ends.last().copied().unwrap_or(0);
        let mut bands = Vec::new();
        let mut starts = Vec::new();
        let mut i = 0;
        let mut cut = ends.partition_point(|&e| e == 0);
        for bit in 0..128 - mass.leading_zeros() {
            let lo = cut;
            while cut < ends.len() && ends[cut] >> bit == 1 {
                cut += 1;
            }
            let width = (cut - lo).next_power_of_two().ilog2().min(bit);
            let shift = bit - width;
            let buckets = 1usize << width;
            bands.push((shift, starts.len().wrapping_sub(buckets)));
            for j in buckets..2 * buckets {
                let q = (j as u128) << shift;
                while i < ends.len() && ends[i] < q {
                    i += 1;
                }
                starts.push(i);
            }
        }
        starts.push(ends.len());
        Self { bands, starts }
    }

    fn bucket(&self, rank: u128) -> usize {
        let q = rank + 1;
        let (shift, offset) = self.bands[q.ilog2() as usize];
        offset.wrapping_add((q >> shift) as usize)
    }

    pub fn select(&self, ends: &[u128], rank: u128) -> usize {
        invert(ends, rank, &self.starts, self.bucket(rank))
    }

    pub fn bytes(&self) -> usize {
        size_of::<Self>()
            + self.bands.capacity() * size_of::<(u32, usize)>()
            + self.starts.capacity() * size_of::<usize>()
    }

    #[cfg(test)]
    pub fn lower(&self, rank: u128) -> usize {
        self.starts[self.bucket(rank)]
    }
}
