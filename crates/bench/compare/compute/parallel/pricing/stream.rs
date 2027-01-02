//! Public deterministic inputs. Solvers receive only the current feed.
use super::market::{Feed, Hub, Lane, Network};

fn draw(key: u64, t: u32, i: usize) -> u64 {
    let mut x = (key ^ (u64::from(t) << 32) ^ i as u64).wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[derive(Clone, Copy)]
pub enum Pattern {
    Refresh,
    Hidden,
    Spread,
    Cluster,
    Raise,
    Repeat,
    Hold,
}

pub struct Stream {
    pub network: Network,
    key: u64,
    tick: u32,
    prices: Vec<u8>,
    changes: Vec<u32>,
}

impl Stream {
    pub fn new(key: u64, n: usize, w: usize) -> Self {
        use super::market::{MAX_ORDERS, MAX_WIDTH};
        assert!((1..=MAX_ORDERS).contains(&n) && (2..=MAX_WIDTH).contains(&w));
        let hubs = (0..8)
            .map(|i| Hub {
                base: 2 * (i % 4),
                express: i >= 4,
            })
            .collect();
        let mut lanes = Vec::with_capacity(n * w);
        let mut prices = Vec::with_capacity(n * w);
        for i in 0..n * w {
            let x = draw(key, 0, i);
            lanes.push(Lane {
                hubs: [(x & 7) as u8, ((x >> 8) & 7) as u8],
                prior: 1 + ((x >> 16) & 7) as u8,
            });
            prices.push(((x >> 24) & 15) as u8);
        }
        Self {
            network: Network::new(w, hubs, lanes).unwrap(),
            key,
            tick: 0,
            prices,
            changes: Vec::with_capacity(n),
        }
    }

    pub fn prepared(key: u64, n: usize, w: usize, pattern: Pattern) -> Self {
        let mut stream = Self::new(key, n, w);
        if matches!(pattern, Pattern::Raise) {
            stream.prices.fill(0);
        }
        stream
    }

    pub fn prices(&self) -> &[u8] {
        &self.prices
    }

    fn change(&mut self, i: usize) -> u32 {
        let delta = 1 + (draw(self.key, self.tick, i) % 15) as u8;
        self.prices[i] = (self.prices[i] + delta) & 15;
        ((i as u32) << 4) | u32::from(self.prices[i])
    }

    pub fn advance(&mut self, pattern: Pattern) -> Feed<'_> {
        let w = self.network.width();
        let size = self.prices.len();
        let n = size / w;
        self.tick = self.tick.checked_add(1).unwrap();
        self.changes.clear();
        match pattern {
            Pattern::Hold => return Feed::Unchanged,
            Pattern::Raise => {
                assert!(self.tick <= 15);
                let mut terms = self.network.intercepts();
                for row in 0..n {
                    let mut best = i16::MIN;
                    let mut picked = 0;
                    for (slot, &price) in self.prices[row * w..(row + 1) * w].iter().enumerate() {
                        let q = i16::from(terms.next().unwrap().max()) - i16::from(price);
                        if q > best {
                            best = q;
                            picked = row * w + slot;
                        }
                    }
                    self.prices[picked] += 1;
                    self.changes
                        .push(((picked as u32) << 4) | u32::from(self.prices[picked]));
                }
                return Feed::Changes(&self.changes);
            }
            Pattern::Refresh => {
                for i in 0..size {
                    self.change(i);
                }
            }
            Pattern::Hidden | Pattern::Spread | Pattern::Cluster => {
                let offset =
                    (draw(self.key, self.tick, size + n) % (n + 1 - n.div_ceil(w)) as u64) as usize;
                for r in 0..n {
                    let i = if matches!(pattern, Pattern::Cluster) {
                        offset * w + r
                    } else {
                        r * w + (draw(self.key, self.tick, size + r) % w as u64) as usize
                    };
                    let record = self.change(i);
                    self.changes.push(record);
                }
                if !matches!(pattern, Pattern::Hidden) {
                    return Feed::Changes(&self.changes);
                }
            }
            Pattern::Repeat => {}
        }
        Feed::Dense(&self.prices)
    }
}
