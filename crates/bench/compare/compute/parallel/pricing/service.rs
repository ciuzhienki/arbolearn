//! One stateful quote book. Invalid feeds leave every cached answer unchanged.
use super::{
    market::{Feed, Network, check_prices, index, quote},
    reduce::Summary,
};

#[derive(Clone, Copy, Eq, PartialEq)]
pub enum Strategy {
    Scan,
    Compare,
    Tournament,
    Update,
}

#[derive(Default, Clone, Copy, Debug, Eq, PartialEq)]
pub struct Work {
    pub incoming: usize,
    pub compared_rows: usize,
    pub rebuilt_rows: usize,
    pub patched_rows: usize,
    pub fallback_rows: usize,
    pub evaluated_slots: usize,
    pub parent_merges: usize,
}

pub struct Service<S: Summary> {
    width: usize,
    strategy: Strategy,
    codes: Vec<u8>,
    prices: Vec<u8>,
    answers: Vec<S::Reply>,
    nodes: Vec<S>,
}

impl<S: Summary> Service<S> {
    pub fn new(
        network: &Network,
        initial: &[u8],
        strategy: Strategy,
    ) -> Result<Self, &'static str> {
        check_prices(initial, network.slots())?;
        if matches!(strategy, Strategy::Tournament | Strategy::Update) && S::PASSES != 1 {
            return Err("indexed service requires a combined reduction");
        }
        let n = network.slots() / network.width();
        let count = match strategy {
            Strategy::Tournament => 2 * network.slots(),
            Strategy::Update => n,
            _ => 0,
        };
        let mut service = Self {
            width: network.width(),
            strategy,
            codes: network.intercepts().map(S::encode).collect(),
            prices: initial.to_vec(),
            answers: vec![S::Reply::default(); n],
            nodes: vec![S::default(); count],
        };
        for row in 0..n {
            service.rebuild(row);
        }
        Ok(service)
    }

    pub fn storage_bytes(&self) -> usize {
        size_of_val(&self.codes[..])
            + size_of_val(&self.prices[..])
            + size_of_val(&self.answers[..])
            + size_of_val(&self.nodes[..])
    }

    fn rebuild(&mut self, row: usize) {
        let w = self.width;
        let start = row * w;
        let range = start..start + w;
        let codes = &self.codes[range.clone()];
        let prices = &self.prices[range];
        self.answers[row] = if self.strategy != Strategy::Tournament {
            let result = S::scan(codes, prices);
            if self.strategy == Strategy::Update {
                self.nodes[row] = result;
            }
            result.reply()
        } else {
            // Children need no padding because merge is commutative and stores the original slot.
            let tree = &mut self.nodes[2 * start..2 * (start + w)];
            for i in 0..w {
                tree[w + i] = S::leaf(codes[i], prices[i], i);
            }
            for j in (1..w).rev() {
                tree[j] = tree[2 * j].merge(tree[2 * j + 1]);
            }
            tree[1].reply()
        };
    }

    fn rescan(&mut self, row: usize, work: &mut Work) {
        self.rebuild(row);
        work.rebuilt_rows += 1;
        work.evaluated_slots += S::PASSES * self.width;
        if self.strategy == Strategy::Tournament {
            work.parent_merges += self.width - 1;
        }
    }

    fn replace(&mut self, row: usize, changes: &[u32], work: &mut Work) {
        let start = row * self.width;
        let mut old = S::default();
        let mut new = S::default();
        for &change in changes {
            let i = index(change);
            let code = self.codes[i];
            old = old.merge(S::leaf(code, self.prices[i], i - start));
            self.prices[i] = quote(change);
            new = new.merge(S::leaf(code, self.prices[i], i - start));
        }
        work.evaluated_slots += 2 * changes.len();
        if let Some(summary) = self.nodes[row].replace(old, new) {
            work.patched_rows += 1;
            self.nodes[row] = summary;
            self.answers[row] = summary.reply();
        } else {
            work.fallback_rows += 1;
            self.rescan(row, work);
        }
    }

    fn repair(&mut self, row: usize, changes: &[u32], work: &mut Work) {
        let w = self.width;
        let start = row * w;
        work.patched_rows += 1;
        work.evaluated_slots += changes.len();
        let tree = &mut self.nodes[2 * start..2 * (start + w)];
        let mut dirty = [0_u64; 5];
        for &update in changes {
            let i = index(update);
            let slot = i - start;
            let mut j = w + slot;
            tree[j] = S::leaf(self.codes[i], quote(update), slot);
            while j > 1 {
                j /= 2;
                if changes.len() == 1 {
                    tree[j] = tree[2 * j].merge(tree[2 * j + 1]);
                    work.parent_merges += 1;
                } else {
                    let bit = 1u64 << (j % 64);
                    let word = &mut dirty[j / 64];
                    if *word & bit != 0 {
                        break;
                    }
                    *word |= bit;
                }
            }
        }
        // A larger parent index is always deeper along the same path.
        if changes.len() > 1 {
            for (part, mut word) in dirty.into_iter().enumerate().rev() {
                while word != 0 {
                    let bit = 63 - word.leading_zeros();
                    let j = 64 * part + bit as usize;
                    word ^= 1_u64 << bit;
                    tree[j] = tree[2 * j].merge(tree[2 * j + 1]);
                    work.parent_merges += 1;
                }
            }
        }
        self.answers[row] = tree[1].reply();
    }

    fn patch(&mut self, row: usize, changes: &[u32], work: &mut Work) {
        if self.strategy == Strategy::Update && changes.len() < self.width {
            return self.replace(row, changes, work);
        }
        for &update in changes {
            self.prices[index(update)] = quote(update);
        }
        if self.strategy == Strategy::Tournament && changes.len() < self.width {
            self.repair(row, changes, work);
        } else {
            self.rescan(row, work);
        }
    }

    pub fn request(&mut self, feed: Feed<'_>, out: &mut [S::Reply]) -> Result<Work, &'static str> {
        self.request_checked(feed, out, || {})
    }

    pub fn request_checked(
        &mut self,
        feed: Feed<'_>,
        out: &mut [S::Reply],
        checked: impl FnOnce(),
    ) -> Result<Work, &'static str> {
        if out.len() != self.answers.len() {
            return Err("missing order outputs");
        }
        feed.validate(&self.prices)?;
        checked();
        let mut work = Work {
            incoming: feed.bytes(),
            ..Work::default()
        };
        match feed {
            Feed::Dense(prices) => {
                for (row, incoming) in prices.chunks_exact(self.width).enumerate() {
                    let lo = row * self.width;
                    let previous = &mut self.prices[lo..lo + self.width];
                    if self.strategy != Strategy::Scan {
                        work.compared_rows += 1;
                        if previous == incoming {
                            continue;
                        }
                    }
                    previous.copy_from_slice(incoming);
                    self.rescan(row, &mut work);
                }
            }
            Feed::Changes(mut pending) => {
                while !pending.is_empty() {
                    let row = index(pending[0]) / self.width;
                    let end = (row + 1) * self.width;
                    let mut k = 1;
                    while k < pending.len() && index(pending[k]) < end {
                        k += 1;
                    }
                    self.patch(row, &pending[..k], &mut work);
                    pending = &pending[k..];
                }
            }
            Feed::Unchanged => {}
        }
        out.copy_from_slice(&self.answers);
        Ok(work)
    }
}
