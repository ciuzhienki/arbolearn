//! A private, serial probe for small, fresh roots. The experiment never modifies stored Q.
use super::{Environment, Halving, Ranking, Search, Utility};
use std::cell::RefCell;

#[derive(Default)]
pub struct Log {
    active: bool,
    enabled: bool,
    reading: bool,
    pub phases: Vec<Phase>,
    pub rows: Vec<Quote>,
    pub offers: Vec<(u64, f64)>,
}

pub struct Phase {
    pub start: usize,
    pub end: usize,
    pub after: u16,
}

pub struct Quote {
    pub slot: u32,
    pub visits: u64,
    pub base: f64,
    pub scale: f64,
    pub raw: f64,
    pub price: f64,
    pub sign: i8,
    pub anchor: Option<(f64, f64, f64)>,
    pub bounds: Option<(f64, f64)>,
    pub from: usize,
    pub to: usize,
}

thread_local! {
    static LOG: RefCell<Log> = RefCell::new(Log::default());
}

// One worker handles one fresh tree at a time. Reuse the recording buffers.
pub fn begin(improve: bool) {
    LOG.with_borrow_mut(|log| {
        log.active = true;
        log.enabled = improve;
        log.reading = false;
        log.phases.clear();
        log.rows.clear();
        log.offers.clear();
    });
}

// The worker performs a second, separately charged read on T and C trees.
pub fn read(improve: bool) {
    LOG.with_borrow_mut(|log| {
        assert!(log.active);
        log.reading = true;
        log.enabled = improve;
    });
}

pub fn inspect<T>(f: impl FnOnce(&Log) -> T) -> T {
    LOG.with_borrow(f)
}

// All test games have unit discount at the root and are single-player or constant-sum.
fn delta(offers: &[(u64, f64)], total: u64) -> f64 {
    if offers.len() < 2 || offers.iter().all(|p| p.1 == offers[0].1) {
        return 0.;
    }
    let mean = offers.iter().map(|&(n, x)| (n as f64) * x).sum::<f64>() / total as f64;
    let gain = offers
        .iter()
        .map(|&(n, x)| (n as f64) * (x - mean).max(0.))
        .sum::<f64>();
    gain / (total + 1) as f64
}

impl<G: Environment> Search<G> {
    fn quote(&self, log: &mut Log, slot: u32, raw: f64, base: f64, scale: f64) -> f64 {
        let mut row = Quote {
            slot,
            raw,
            price: raw,
            base,
            scale,
            visits: self.root_new[slot as usize],
            bounds: None,
            sign: 0,
            anchor: None,
            from: log.offers.len(),
            to: log.offers.len(),
        };
        if log.enabled && row.visits > 2 {
            let root = self.store.node(self.root).unwrap();
            let i = self.store.stat(self.root, slot).unwrap();
            let stats = &self.store.stats;
            let id = stats.child[i];
            if let Some(child) = self.store.node(id)
                && !child.chance
                && child.count > 2
                && self.store.edge_proof(i, id).is_none()
            {
                assert_eq!(row.visits, child.count);
                let (payment, discount) = self.store.reward(i);
                assert_eq!(discount, 1.);
                let reward = payment.of(root.player);
                let initial = child.eval.of(root.player);
                let cached = stats.q[i].of(root.player);
                row.anchor = Some((reward, initial, cached));
                let mut sum = initial;
                row.sign = if root.player == child.player { 1 } else { -1 };
                row.bounds = self.store.edge_interval(i, id, root.player);
                let mut total = 0;
                for j in self.store.touched(id) {
                    let n = stats.visits[j];
                    if n > 0 {
                        log.offers.push((n, stats.q[j].of(child.player)));
                        sum += stats.q[j].of(root.player) * (n as f64);
                        total += n;
                    }
                }
                assert_eq!(total + 1, child.count);
                row.to = log.offers.len();
                let adjustment = delta(&log.offers[row.from..], total);
                // The child is unique to this root edge. Deeper, shared grandchildren can
                // change independently. Use the offers that actually contributed to this price.
                assert!((reward + sum / (child.count as f64) - cached).abs() < 1e-12);
                let clamp = |x: f64| row.bounds.map_or(x, |(lo, hi)| x.clamp(lo, hi));
                assert_eq!(clamp(cached), raw);
                row.price = clamp(cached + f64::from(row.sign) * adjustment);
            }
        }
        let result = row.price;
        log.rows.push(row);
        result
    }

    pub(super) fn cut_advance(
        &self,
        h: &mut Halving,
        order: Ranking,
        count: impl Fn(u32) -> u32,
    ) -> bool {
        let shrink = h
            .phases
            .get(h.phase + 1)
            .is_some_and(|&(k, _)| k < h.survivors.len());
        if !shrink {
            return h.advance(order, self.config.reconsider, count);
        }
        LOG.with_borrow_mut(|log| {
            if !log.active {
                return h.advance(order, self.config.reconsider, count);
            }
            assert!(!self.config.reconsider && self.in_flight == 0 && h.values.len() <= 16);
            let start = log.rows.len();
            for &e in &h.survivors {
                let k = e as usize;
                h.values[k] = self.quote(log, e, h.values[k], h.base[k], order.scale);
            }
            let advanced = h.advance(order, false, count);
            // The caller may allocate again without recomputing the survivor scores.
            for row in &log.rows[start..] {
                h.values[row.slot as usize] = row.raw;
            }
            log.phases.push(Phase {
                start,
                end: log.rows.len(),
                after: h.survivors.iter().fold(0, |m, &e| m | 1 << e),
            });
            advanced
        })
    }

    pub(super) fn cut_play(&self, edge: u32, q: f64, h: &Halving, scale: f64) -> f64 {
        LOG.with_borrow_mut(|log| {
            if !log.reading {
                return q;
            }
            self.quote(log, edge, q, h.base[edge as usize], scale)
        })
    }
}
