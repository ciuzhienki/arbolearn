//! Recover labels present in just one list without changing the paid scores.
use super::{Posterior, Rng, rank};
use std::collections::HashMap;

impl Posterior {
    /// Paid indices present in exactly one list, grouped by that list.
    pub fn exclusive(&self, rng: &mut Rng) -> Vec<Vec<usize>> {
        let n = self.slots.len();
        let k = self.stops.len();
        let positions: HashMap<_, _> = self.slots[..self.initial]
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, i))
            .collect();
        let mut owner = vec![k; n];
        for (list, stop) in self.stops.iter().enumerate() {
            let old = &mut owner[positions[&stop.terminal]];
            *old = if *old == k { list } else { usize::MAX };
        }
        let width = u128::from(self.hi - self.lo);
        let mut mass = 0u128;
        let ends: Vec<_> = self
            .counts
            .iter()
            .map(|&c| {
                mass += width * u128::from(c);
                mass
            })
            .collect();
        let mut seen = self.initial;
        for (list, stop) in self.stops.iter().enumerate() {
            loop {
                let hidden = ends[seen - 1];
                while hidden > 0 {
                    let r = rank(self.upper, rng);
                    if r >= hidden {
                        break;
                    }
                    let at = ends[..seen].partition_point(|&end| end <= r);
                    if owner[at] != list {
                        owner[at] = usize::MAX;
                    }
                }
                if seen == stop.end {
                    break;
                }
                owner[seen] = list;
                seen += 1;
            }
        }
        let mut out = vec![Vec::new(); k];
        for (pos, group) in owner.into_iter().enumerate() {
            assert_ne!(group, k);
            if group < k {
                out[group].push(pos);
            }
        }
        out
    }
}
