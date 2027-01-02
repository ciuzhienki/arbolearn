//! Immutable transfer stages and exact first-leg intercepts in monetary ticks.

pub const MAX_ORDERS: usize = 4096;
pub const MAX_WIDTH: usize = 257;

#[derive(Clone, Copy)]
pub struct Hub {
    pub base: u8,
    pub express: bool,
}

#[derive(Clone, Copy)]
pub struct Lane {
    pub hubs: [u8; 2],
    pub prior: u8,
}

pub struct Network {
    width: usize,
    hubs: Vec<Hub>,
    lanes: Vec<Lane>,
}

impl Network {
    pub fn new(width: usize, hubs: Vec<Hub>, lanes: Vec<Lane>) -> Result<Self, &'static str> {
        if !(2..=MAX_WIDTH).contains(&width)
            || lanes.is_empty()
            || !lanes.len().is_multiple_of(width)
            || lanes.len() / width > MAX_ORDERS
        {
            return Err("unsupported shape");
        }
        if !(1..=256).contains(&hubs.len())
            || hubs.iter().any(|hub| !matches!(hub.base, 0 | 2 | 4 | 6))
            || lanes.iter().any(|lane| {
                !(1..=8).contains(&lane.prior)
                    || lane.hubs.iter().any(|&id| id as usize >= hubs.len())
            })
        {
            return Err("invalid network");
        }
        Ok(Self { width, hubs, lanes })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn slots(&self) -> usize {
        self.lanes.len()
    }

    pub fn hubs(&self) -> &[Hub] {
        &self.hubs
    }
    pub fn lanes(&self) -> &[Lane] {
        &self.lanes
    }

    // Each rule uses its own hub decision. The expected hub bonus in ticks is respectively six, twelve, or eight if the express service is active.
    pub fn intercepts(&self) -> impl Iterator<Item = Terms> + '_ {
        self.lanes.iter().map(|lane| {
            let [a, b] = lane.hubs.map(|index| self.hubs[index as usize]);
            let base = (a.base + b.base) / 2;
            let bonus = u8::from(a.express) + u8::from(b.express);
            Terms(base | (bonus << 3) | ((lane.prior - 1) << 5))
        })
    }
}

/// One byte captures the delivery value, number of express hubs, and prior.
#[derive(Clone, Copy)]
pub struct Terms(u8);

impl Terms {
    pub fn code(self) -> u8 {
        self.0
    }

    pub fn bonus(self) -> u8 {
        (self.0 >> 3) & 3
    }

    pub fn max(self) -> u8 {
        (self.0 & 7) + 6 * self.bonus()
    }
}

// Prices are one unsigned byte per lane with four significant bits.
// A sparse update packs the replacement value into the low four bits.
#[derive(Clone, Copy)]
pub enum Feed<'a> {
    Dense(&'a [u8]),
    Changes(&'a [u32]),
    Unchanged,
}

impl Feed<'_> {
    pub fn validate(&self, old: &[u8]) -> Result<(), &'static str> {
        match *self {
            Self::Dense(prices) => check_prices(prices, old.len()),
            Self::Changes(changes) => {
                let mut next = 0;
                for &code in changes {
                    let i = index(code);
                    if i < next || i >= old.len() || old[i] == quote(code) {
                        return Err("bad change list");
                    }
                    next = i + 1;
                }
                Ok(())
            }
            Self::Unchanged => Ok(()),
        }
    }

    pub fn bytes(&self) -> usize {
        match *self {
            Self::Dense(prices) => prices.len(),
            Self::Changes(changes) => size_of_val(changes),
            Self::Unchanged => 0,
        }
    }
}

pub fn check_prices(prices: &[u8], len: usize) -> Result<(), &'static str> {
    if prices.len() != len || prices.iter().fold(0, |bits, &price| bits | price) > 15 {
        return Err("bad price vector");
    }
    Ok(())
}

pub fn index(code: u32) -> usize {
    (code >> 4) as usize
}

pub fn quote(code: u32) -> u8 {
    (code & 15) as u8
}
