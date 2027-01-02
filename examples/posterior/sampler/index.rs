//! Cumulative integer weights with temporary removals. All sums are bounded by the original checked total, even while restoring a row.

pub(super) struct Index {
    tree: Vec<u64>,
    pub(super) total: u64,
}

fn width(i: usize) -> usize {
    1 << i.trailing_zeros()
}

impl Index {
    pub(super) fn new(weights: impl Iterator<Item = u64>) -> Self {
        let mut tree: Vec<_> = weights.collect();
        let total = tree.iter().sum();
        for i in 1..=tree.len() {
            let (prefix, tail) = tree.split_at_mut(i);
            if let (Some(own), Some(parent)) = (prefix.last(), tail.get_mut(width(i) - 1)) {
                *parent += own;
            }
        }
        Self { tree, total }
    }

    pub(super) fn select(&self, mut rank: u64) -> usize {
        debug_assert!(rank < self.total);
        let mut slot = 0;
        let mut step = 1 << self.tree.len().ilog2();
        while step != 0 {
            let next = slot + step;
            if let Some(&weight) = self.tree.get(next - 1)
                && weight <= rank
            {
                rank -= weight;
                slot = next;
            }
            step >>= 1;
        }
        slot
    }

    pub(super) fn remove(&mut self, slot: usize, mass: u64) {
        self.total -= mass;
        self.update(slot, |v| v - mass);
    }

    pub(super) fn restore(&mut self, slot: usize, mass: u64) {
        self.total += mass;
        self.update(slot, |v| v + mass);
    }

    fn update(&mut self, slot: usize, change: impl Fn(u64) -> u64) {
        let mut i = slot + 1;
        while let Some(v) = self.tree.get_mut(i - 1) {
            *v = change(*v);
            i += width(i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_rank_remains_reachable_across_removals() {
        for n in 1..38 {
            let weights: Vec<u64> = (1..=n as u64).map(|i| 1 + i % 7).collect();
            let mut index = Index::new(weights.iter().copied());
            let mut live = weights.clone();
            let check = |index: &Index, live: &[u64]| {
                let mut r = 0;
                for (i, &p) in live.iter().enumerate() {
                    for _ in 0..p {
                        assert_eq!(index.select(r), i);
                        r += 1;
                    }
                }
                assert_eq!(r, index.total);
            };
            check(&index, &live);
            for i in (0..n).step_by(2).chain((1..n).step_by(2)) {
                index.remove(i, weights[i]);
                live[i] = 0;
                check(&index, &live);
            }
            for i in (0..n).rev() {
                index.restore(i, weights[i]);
                live[i] = weights[i];
                check(&index, &live);
            }
        }
    }
}
