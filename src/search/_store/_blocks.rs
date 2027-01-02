//! The statistics blocks of the store: a slot for each touched edge, in an append-only block per node that moves to the next power-of-two size class when it fills.

use super::{_slots, Block, NONE, Node, Store};
use crate::game::Utility;

impl<U> Node<U> {
    /// Subtraction can erase the entire tail, or leave a spurious positive
    /// residue, when adding small probabilities to a dominant one rounded
    /// away part of their mass. Recount within one rounding unit per edge
    /// of the original normalized sum, and only on a drop by at least half.
    /// Removing many similar small weights must not rescan on every visit.
    #[inline]
    pub(in crate::search) fn mass_after_removing(&self, removed: f64) -> Option<f64> {
        let left = self.untouched_mass - removed;
        (left >= removed || left > f64::from(self.len) * f64::EPSILON).then_some(left)
    }
}

impl<A: Copy, U: Utility> Store<A, U> {
    /// Gives an edge a statistics slot, if it has none, and returns its global statistics index.
    pub fn touch(&mut self, n: u32, edge: u32) -> Option<usize> {
        if let Some(i) = self.stat(n, edge) {
            return Some(i);
        }
        let node = self.node(n)?;
        if edge >= node.len {
            return None;
        }
        let (block, len, slots) = (node.stats, node.len, node.slots);
        let slots = _slots::insert(&mut self.slot, slots, len, edge, block.len)?;
        let prior = self.probability(n, edge);
        let block = if block.len == 0 || block.len.is_power_of_two() {
            self.grow(block)
        } else {
            block
        };
        let slot = block.len;
        let index = (block.off + slot) as usize;
        let node = self.node_mut(n)?;
        node.slots = slots;
        node.stats = Block {
            len: slot + 1,
            ..block
        };
        if slot + 1 == node.len {
            node.untouched_mass = 0.;
        } else if let Some(mass) = node.mass_after_removing(prior) {
            node.untouched_mass = mass;
        } else {
            self.recount_untouched(n, len);
        }
        let s = &mut self.stats;
        *s.edge.get_mut(index)? = edge;
        *s.visits.get_mut(index)? = 0;
        *s.flight.get_mut(index)? = 0;
        *s.q.get_mut(index)? = U::zero();
        *s.child.get_mut(index)? = NONE;
        if self.rewards {
            *s.reward.get_mut(index)? = (U::zero(), 1.0);
        }
        Some(index)
    }

    #[cold]
    fn recount_untouched(&mut self, node: u32, len: u32) {
        // The slot table already excludes the new edge. The static order
        // puts every zero after the last positive probability.
        let mass = self
            .untouched(node, len)
            .map(|e| self.probability(node, e))
            .take_while(|&p| p > 0.)
            .sum();
        if let Some(record) = self.node_mut(node) {
            record.untouched_mass = mass;
        }
    }

    /// Moves a full block to the next size class and frees the old one.
    fn grow(&mut self, block: Block) -> Block {
        let class = if block.off == NONE {
            0
        } else {
            block.class() + 1
        };
        let off = self.allocate(class);
        let s = &mut self.stats;
        if block.off != NONE {
            // Each parallel array owns both blocks. Copy the occupied ranges in bulk.
            let from = block.off as usize..block.off as usize + block.len as usize;
            let to = off as usize;
            s.edge.copy_within(from.clone(), to);
            s.visits.copy_within(from.clone(), to);
            s.flight.copy_within(from.clone(), to);
            s.q.copy_within(from.clone(), to);
            s.child.copy_within(from.clone(), to);
            if self.rewards {
                s.reward.copy_within(from, to);
            }
            if let Some(list) = s.free.get_mut(block.class() as usize) {
                list.push(block.off);
            }
        }
        Block {
            off,
            len: block.len,
        }
    }

    /// Returns the offset of a free block of `2^class` slots, extending the arrays if no freed block fits.
    pub(super) fn allocate(&mut self, class: u8) -> u32 {
        let s = &mut self.stats;
        while s.free.len() <= class as usize {
            s.free.push(Vec::new());
        }
        if let Some(off) = s.free.get_mut(class as usize).and_then(Vec::pop) {
            return off;
        }
        let off = u32::try_from(s.edge.len()).unwrap_or(NONE);
        let size = 1_usize << class;
        s.edge.resize(s.edge.len() + size, NONE);
        s.visits.resize(s.visits.len() + size, 0);
        s.flight.resize(s.flight.len() + size, 0);
        s.q.resize(s.q.len() + size, U::zero());
        s.child.resize(s.child.len() + size, NONE);
        if self.rewards {
            s.reward.resize(s.reward.len() + size, (U::zero(), 1.0));
        }
        off
    }

    /// The global statistics indices of the touched edges of a node, in the order they were touched.
    pub fn touched(&self, n: u32) -> std::ops::Range<usize> {
        self.node(n).map_or(0..0, |node| {
            if node.stats.off == NONE {
                0..0
            } else {
                node.stats.off as usize..(node.stats.off + node.stats.len) as usize
            }
        })
    }

    /// Untouched edges below `end`, in prior order. Skip the entire touched prefix when no table is needed.
    pub fn untouched(&self, n: u32, end: u32) -> impl Iterator<Item = u32> + '_ {
        let (start, end, slots, width) = self.node(n).map_or((0, 0, NONE, 0), |node| {
            let start = if node.slots == NONE {
                node.stats.len
            } else {
                0
            };
            (start, end.min(node.len), node.slots, node.len)
        });
        (start..end).filter(move |&e| {
            slots == NONE || _slots::lookup(&self.slot, slots, width, e).is_none()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::ZeroSum;
    use crate::search::_store::Kind;

    #[test]
    fn tiny_untouched_tail_recovers_once_even_with_a_gap_in_the_slots() {
        let actions: Vec<u16> = (0..1025).collect();
        let tiny = 2_f32.powi(-70);
        let mut priors = vec![tiny; actions.len()];
        priors[0] = 1.;
        let mut store = Store::new();
        let root = store.push(Kind::Awaiting, 0, ZeroSum(0.), &actions);
        store.evaluate(root, ZeroSum(0.), &actions, &priors);
        store.touch(root, 512).unwrap();
        store.touch(root, 0).unwrap();
        let p = f64::from(tiny);
        for edge in (1..1025).filter(|&e| e != 512) {
            let info = store.node(root).unwrap();
            let left = info.len - info.stats.len;
            assert_eq!(info.untouched_mass, f64::from(left) * p);
            if left > 1 {
                assert!(info.mass_after_removing(p).is_some());
            }
            store.touch(root, edge).unwrap();
        }
        assert_eq!(store.node(root).unwrap().untouched_mass, 0.);
    }

    #[test]
    fn a_prefix_needs_no_lookup_table_and_a_gap_survives_compaction() {
        let actions: Vec<u16> = (0..4096).collect();
        let mut store = Store::new();
        let root = store.push(Kind::Awaiting, 0, ZeroSum(0.0), &actions);
        store.evaluate(root, ZeroSum(0.0), &actions, &[1.0; 4096]);
        assert!(store.slot.is_empty());
        assert!(store.priors.is_empty());
        for edge in 0..128 {
            let i = store.touch(root, edge).unwrap();
            store.stats.visits[i] = u64::from(edge) + 1;
        }
        assert!(store.slot.is_empty());
        assert_eq!(store.stat(root, 128), None);
        assert_eq!(store.untouched(root, 128).next(), None);
        assert!(store.untouched(root, 132).eq(128..132));
        let (mut copy, _) = store.compact(root);
        assert!(copy.slot.is_empty());
        assert!(copy.priors.is_empty());
        for edge in [4095, 256, 128] {
            let i = copy.touch(0, edge).unwrap();
            copy.stats.visits[i] = u64::from(edge) + 1;
        }
        // A 128-entry directory and seven 32-entry pages cover all touched moves.
        assert_eq!(copy.slot.len(), 128 + 7 * 32);
        let (mut copy, _) = copy.compact(0);
        assert!(
            copy.untouched(0, 4096)
                .eq((129..4095).filter(|&e| e != 256))
        );
        for edge in 0..4096 {
            let hit = copy.stat(0, edge);
            if edge <= 128 || matches!(edge, 256 | 4095) {
                let i = hit.unwrap();
                assert_eq!(copy.stats.visits[i], u64::from(edge) + 1);
                assert_eq!(copy.touch(0, edge), Some(i));
            } else {
                assert_eq!(hit, None);
            }
        }
        assert_eq!(copy.touched(0).len(), 131);
    }

    #[test]
    fn gaps_allocate_only_the_touched_pages() {
        let actions: Vec<u32> = (0..65536).collect();
        let mut store: Store<_, ZeroSum> = Store::new();
        let root = store.push(Kind::Awaiting, 0, ZeroSum(0.), &actions);
        store.evaluate(root, ZeroSum(0.), &actions, &vec![1.; actions.len()]);
        for k in 0..64 {
            let edge = 1024 * k + 31;
            let hit = store.touch(root, edge).unwrap();
            store.stats.visits[hit] = u64::from(edge);
            assert_eq!(store.slot.len(), 2048 + 32 * (k as usize + 1));
        }
        // A new action on each existing page needs no additional table.
        for k in 0..64 {
            let edge = 1024 * k;
            let hit = store.touch(root, edge).unwrap();
            store.stats.visits[hit] = u64::from(edge);
        }
        assert_eq!(store.slot.len(), 4096);
        let (copy, _) = store.compact(root);
        let untouched = (0..65536).filter(|e| !matches!(e % 1024, 0 | 31));
        assert!(copy.untouched(0, 65536).eq(untouched));
        assert_eq!(copy.slot.len(), 4096);
        for slot in copy.touched(0) {
            let edge = copy.stats.edge[slot];
            assert_eq!(copy.stat(0, edge), Some(slot));
            assert_eq!(copy.stats.visits[slot], u64::from(edge));
        }
    }

    #[test]
    fn interleaved_tables_survive_growth_reset_and_relocation() {
        for width in [31_u32, 1023, 1024, 1025, 4097] {
            let mut store: Store<_, ZeroSum> = Store::new();
            store.rewards = true;
            let moves: Vec<u32> = (0..width).collect();
            let mut add = || {
                let node = store.push(Kind::Awaiting, 0, ZeroSum(0.), &moves);
                store.evaluate(node, ZeroSum(0.), &moves, &vec![1.; width as usize]);
                node
            };
            let (unused, root, child) = (add(), add(), add());
            let mut seen = vec![false; width as usize];
            for (k, edge) in (0..width).rev().step_by(3).enumerate() {
                for n in [unused, root, child] {
                    let i = store.touch(n, edge).unwrap();
                    store.stats.visits[i] = (k + 1) as u64;
                    store.stats.flight[i] = (k + 3) as u64;
                    store.stats.q[i] = ZeroSum(f64::from(edge));
                    store.stats.reward[i] = (ZeroSum(f64::from(n)), 0.75);
                }
                seen[edge as usize] = true;
            }
            let link = store.stat(root, width - 1).unwrap();
            store.stats.child[link] = child;
            for n in [root, child] {
                for (k, i) in store.touched(n).enumerate() {
                    assert_eq!(store.stats.flight[i], (k + 3) as u64);
                    store.stats.flight[i] = 0;
                }
            }
            let (mut copy, order) = store.compact(root);
            assert_eq!(order, [root, child]);
            for (n, old) in [(0, root), (1, child)] {
                assert_eq!(copy.stat(n, width), None);
                assert!(
                    copy.untouched(n, width + 1)
                        .eq((0..width).filter(|&e| !seen[e as usize]))
                );
                for (k, edge) in (0..width).rev().step_by(3).enumerate() {
                    let slot = copy.stat(n, edge).unwrap();
                    assert_eq!(copy.stats.visits[slot], (k + 1) as u64);
                    assert_eq!(copy.stats.q[slot], ZeroSum(f64::from(edge)));
                    assert_eq!(copy.stats.reward[slot], (ZeroSum(f64::from(old)), 0.75));
                }
            }
            copy.reset_statistics();
            for n in [0, 1] {
                for edge in 0..width {
                    let old = copy.stat(n, edge);
                    assert_eq!(old.is_some(), seen[edge as usize]);
                    let slot = copy.touch(n, edge).unwrap();
                    assert_eq!(copy.stats.visits[slot], 0);
                }
                assert_eq!(copy.untouched(n, width).count(), 0);
            }
        }
    }

    #[test]
    fn slots_stay_stable_while_blocks_grow_through_size_classes() {
        let mut store: Store<u16, ZeroSum> = Store::new();
        let actions: Vec<u16> = (0..20).collect();
        let a = store.push(Kind::Awaiting, 0, ZeroSum(0.0), &actions);
        let b = store.push(Kind::Awaiting, 1, ZeroSum(0.0), &actions);
        store.evaluate(a, ZeroSum(0.0), &actions, &[0.05; 20]);
        store.evaluate(b, ZeroSum(0.0), &actions, &[0.05; 20]);
        // Touch the edges of both nodes in an interleaved order, marking each with its edge number.
        for edge in [3_u32, 0, 7, 19, 5, 11, 2, 13, 17, 1] {
            for n in [a, b] {
                let i = store.touch(n, edge).unwrap();
                store.stats.visits[i] = u64::from(edge + 100 * n);
            }
        }
        for edge in [3_u32, 0, 7, 19, 5, 11, 2, 13, 17, 1] {
            for n in [a, b] {
                let i = store.stat(n, edge).unwrap();
                assert_eq!(store.stats.edge[i], edge);
                assert_eq!(store.stats.visits[i], u64::from(edge + 100 * n));
            }
        }
        assert_eq!(store.node(a).unwrap().stats.len, 10);
        assert_eq!(store.node(a).unwrap().stats.class(), 4);
        // Freed blocks of smaller classes are reused by later growth.
        assert!(store.stats.free.iter().any(|list| !list.is_empty()));
        assert!((store.node(a).unwrap().untouched_mass - 0.5).abs() < 1e-6);
    }
}
