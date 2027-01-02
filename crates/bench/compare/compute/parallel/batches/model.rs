//! A completely specified inventory problem with shared continuation states.
use crate::packed::Graph;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Variant {
    Base,
    Shift,
    Mirror,
    Split,
}

#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub roots: usize,
    pub width: usize,
    pub horizon: usize,
    pub seed: u64,
    pub variant: Variant,
}

#[derive(Clone, Copy, Debug)]
pub struct Demand {
    pub mass: i64,
    pub amount: usize,
    pub regime: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Store {
    pub stock: usize,
    pub price: i64,
    pub cost: i64,
    pub demand: [Demand; 2],
}

pub struct Model {
    pub spec: Spec,
    pub capacity: usize,
    pub unit: usize,
    pub levels: Vec<usize>,
    pub stores: Vec<Store>,
    pub lookup: Vec<[usize; 64]>,
}

pub struct Rows {
    pub levels: Vec<usize>,
    pub states: Vec<(f64, f64, f64, usize)>,
    pub actions: Vec<(f64, usize)>,
    pub outcomes: Vec<(f64, f64, f64, usize)>,
}

// The finalizer of SplitMix64 gives fixed public instance identities.
fn scramble(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl Store {
    fn new(seed: u64, id: usize, depth: usize, unit: usize) -> Self {
        let word = scramble(seed ^ (id as u64) ^ ((depth as u64) << 48));
        let regime = if depth == 0 {
            word as usize % 8
        } else {
            id / 8
        };
        let stock = if depth == 0 { 0 } else { (id % 8) * unit };
        let low = (regime + 1) * (unit / 2) + (word >> 12) as usize % (unit / 2);
        let high = low + 2 * unit + (word >> 20) as usize % unit;
        let mass = if (word >> 9) & 7 == 0 {
            4
        } else {
            1 + ((word >> 28) % 3) as i64
        };
        let demand = std::array::from_fn(|k| Demand {
            mass: if k == 0 { mass } else { 4 - mass },
            amount: if k == 0 { low } else { high },
            regime: (3 * regime + depth + 5 * k + 1) % 8,
        });
        Self {
            stock,
            price: 9 + ((word >> 3) & 3) as i64,
            cost: 3 + ((word >> 5) & 3) as i64,
            demand,
        }
    }

    pub fn branches(&self) -> &[Demand] {
        if self.demand[0].mass == 4 {
            &self.demand[..1]
        } else {
            &self.demand
        }
    }
}

impl Model {
    pub fn new(spec: Spec) -> Result<Self, String> {
        if !(1..=4096).contains(&spec.roots)
            || !matches!(spec.width, 65 | 257)
            || !(1..=8).contains(&spec.horizon)
        {
            return Err("unsupported dimensions".into());
        }
        let capacity = spec.width - 1;
        let unit = capacity / 8;
        let mut stores: Vec<_> = (0..spec.roots)
            .map(|i| Store::new(spec.seed, i, 0, unit))
            .collect();
        let mut levels = vec![0, spec.roots];
        let mut lookup = vec![[usize::MAX; 64]; spec.horizon];
        for depth in 1..spec.horizon {
            // Each menu reaches every inventory bin between its two endpoints.
            let mut live = 0u64;
            for store in &stores[levels[depth - 1]..levels[depth]] {
                for event in store.branches() {
                    let lo = store.stock.saturating_sub(event.amount) / unit;
                    let hi = (capacity - event.amount) / unit;
                    let mask = (1u64 << (1 + hi - lo)) - 1;
                    live |= mask << (8 * event.regime + lo);
                }
            }
            while live != 0 {
                let id = live.trailing_zeros() as usize;
                live &= live - 1;
                lookup[depth][id] = stores.len();
                stores.push(Store::new(spec.seed, id, depth, unit));
            }
            levels.push(stores.len());
        }
        Ok(Self {
            spec,
            capacity,
            unit,
            levels,
            stores,
            lookup,
        })
    }

    pub fn width(&self, index: usize) -> usize {
        if index < self.spec.roots {
            self.spec.width
        } else {
            9 - self.stores[index].stock / self.unit
        }
    }

    pub fn target(&self, index: usize, slot: usize) -> usize {
        let slot = if self.spec.variant == Variant::Mirror {
            self.width(index) - 1 - slot
        } else {
            slot
        };
        if index < self.spec.roots {
            slot
        } else {
            self.stores[index].stock + slot * self.unit
        }
    }

    // Split legal levels into smaller consecutive parts without changing any graph row.
    fn boundaries(&self) -> Vec<usize> {
        let mut levels = vec![0];
        for range in self.levels.windows(2) {
            if self.spec.variant == Variant::Split {
                let size = (range[1] - range[0]).div_ceil(4);
                levels.extend((range[0] + size..range[1]).step_by(size));
            }
            levels.push(range[1]);
        }
        levels.push(self.stores.len() + 1);
        levels
    }

    pub fn rows(&self) -> Rows {
        let mut n = 0;
        let mut e = 0;
        for (i, store) in self.stores.iter().enumerate() {
            n += self.width(i);
            e += self.width(i) * store.branches().len();
        }
        let mut states = Vec::with_capacity(self.stores.len() + 1);
        let mut actions = Vec::with_capacity(n);
        let mut outcomes = Vec::with_capacity(e);
        for (depth, bounds) in self.levels.windows(2).enumerate() {
            let final_day = depth + 1 == self.spec.horizon;
            for i in bounds[0]..bounds[1] {
                let store = &self.stores[i];
                let forecast = (2 + store
                    .branches()
                    .iter()
                    .map(|d| d.amount * d.mass as usize)
                    .sum::<usize>())
                    / 4;
                let centre = if self.spec.variant == Variant::Shift {
                    self.capacity - forecast
                } else {
                    forecast
                };
                for slot in 0..self.width(i) {
                    let y = self.target(i, slot);
                    let prior = 1 + self.capacity.saturating_sub(4 * y.abs_diff(centre));
                    for event in store.branches() {
                        let sold = y.min(event.amount);
                        let left = y - sold;
                        let net = store.price * sold as i64
                            - store.cost * (y - store.stock) as i64
                            - left as i64
                            - 2 * (event.amount - sold) as i64;
                        let (discount, next) = if final_day {
                            (0., self.stores.len())
                        } else {
                            let key = 8 * event.regime + left / self.unit;
                            (0.875, self.lookup[depth + 1][key])
                        };
                        outcomes.push((
                            event.mass as f64,
                            net as f64 / (16 * self.capacity) as f64,
                            discount,
                            next,
                        ));
                    }
                    actions.push((prior as f64, outcomes.len()));
                }
                states.push((0., 0., 0.125, actions.len()));
            }
        }
        states.push((0., 1., 1., actions.len()));
        Rows {
            levels: self.boundaries(),
            states,
            actions,
            outcomes,
        }
    }
}

impl Rows {
    pub fn pack(&self) -> Result<Graph, String> {
        Graph::new(&self.levels, &self.states, &self.actions, &self.outcomes)
    }
}
