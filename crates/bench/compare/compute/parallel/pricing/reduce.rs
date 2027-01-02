//! Exact integer reductions. The first local slot wins every tie.
use super::market::Terms;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Decision {
    pub numerator: i64,
    pub denominator: u64,
    pub best: u16,
    pub mode: u16,
}

pub trait Summary: Default + Copy {
    type Reply: Default + Copy;
    const PASSES: usize = 1;
    fn encode(terms: Terms) -> u8;
    fn leaf(code: u8, price: u8, i: usize) -> Self;
    fn merge(self, other: Self) -> Self;
    fn reply(self) -> Self::Reply;

    fn replace(self, _old: Self, _new: Self) -> Option<Self> {
        None
    }

    fn scan(codes: &[u8], prices: &[u8]) -> Self {
        let mut result = Self::default();
        for (i, (&c, &q)) in codes.iter().zip(prices).enumerate() {
            result = result.merge(Self::leaf(c, q, i));
        }
        result
    }
}

// Scores range from -15 to 18. A one-tick offset above the minimum leaves zero as the identity, even for the last legal slot.
fn rank(value: i16, slot: usize) -> u16 {
    ((value + 16) as u16) << 9 | (511 - slot as u16)
}

fn winner(rank: u16) -> u16 {
    511 - (rank & 511)
}

// The full rank includes the original slot. A changed winner that loses ground needs a fresh scan unless this batch certifies a replacement.
fn updated<T: Ord>(winner: T, removed: T, added: T) -> Option<T> {
    if winner > removed {
        Some(winner.max(added))
    } else if added >= winner {
        Some(added)
    } else {
        None
    }
}

#[derive(Copy, Clone, Default)]
pub struct Maximum(u16);

impl Summary for Maximum {
    type Reply = Decision;
    fn encode(terms: Terms) -> u8 {
        terms.max()
    }

    fn leaf(value: u8, price: u8, i: usize) -> Self {
        Self(rank(i16::from(value) - i16::from(price), i))
    }

    fn merge(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }

    fn replace(self, old: Self, new: Self) -> Option<Self> {
        updated(self.0, old.0, new.0).map(Self)
    }

    fn reply(self) -> Decision {
        Decision {
            numerator: i64::from(self.0 >> 9) - 16,
            denominator: 1,
            best: winner(self.0),
            mode: winner(self.0),
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Prior {
    return_sum: i32,
    mass: u32,
    best: u16,
    mode: u16,
}

impl Summary for Prior {
    type Reply = Decision;
    fn encode(t: Terms) -> u8 {
        t.code()
    }

    fn leaf(c: u8, price: u8, i: usize) -> Self {
        let weight = u32::from(c >> 5) + 1;
        let value = i16::from((c & 7) + 3 * ((c >> 3) & 3)) - i16::from(price);
        Self {
            return_sum: i32::from(value) * weight as i32,
            mass: weight,
            best: rank(value, i),
            mode: rank(weight as i16, i),
        }
    }

    fn merge(self, other: Self) -> Self {
        Self {
            return_sum: self.return_sum + other.return_sum,
            mass: self.mass + other.mass,
            best: self.best.max(other.best),
            mode: self.mode.max(other.mode),
        }
    }

    fn reply(self) -> Decision {
        Decision {
            numerator: i64::from(self.return_sum),
            denominator: u64::from(self.mass),
            best: winner(self.best),
            mode: winner(self.mode),
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Forward {
    return_sum: i64,
    mass: u64,
    mode: u64,
    best: u16,
}

impl Summary for Forward {
    type Reply = Decision;
    fn encode(t: Terms) -> u8 {
        t.code()
    }

    fn leaf(c: u8, price: u8, i: usize) -> Self {
        let value = i16::from((c & 7) + 4 * ((c >> 3) & 3)) - i16::from(price);
        let mass = u64::from(1 + (c >> 5)) << (value + 15);
        Self {
            return_sum: i64::from(value) * mass as i64,
            mass,
            mode: (mass << 9) | (511 - i as u64),
            best: rank(value, i),
        }
    }

    fn merge(self, other: Self) -> Self {
        Self {
            return_sum: self.return_sum + other.return_sum,
            mass: self.mass + other.mass,
            mode: self.mode.max(other.mode),
            best: self.best.max(other.best),
        }
    }

    fn reply(self) -> Decision {
        Decision {
            numerator: self.return_sum,
            denominator: self.mass,
            best: winner(self.best),
            mode: winner(self.mode as u16),
        }
    }
}

#[derive(Default, Clone, Copy)]
pub struct Together(Prior, Maximum, Forward);

impl Summary for Together {
    type Reply = [Decision; 3];

    fn encode(t: Terms) -> u8 {
        t.code()
    }

    fn leaf(c: u8, price: u8, i: usize) -> Self {
        Self(
            Prior::leaf(c, price, i),
            Maximum::leaf((c & 7) + 6 * ((c >> 3) & 3), price, i),
            Forward::leaf(c, price, i),
        )
    }

    fn merge(self, other: Self) -> Self {
        Self(
            self.0.merge(other.0),
            self.1.merge(other.1),
            self.2.merge(other.2),
        )
    }

    fn replace(self, old: Self, new: Self) -> Option<Self> {
        let high = self.1.replace(old.1, new.1)?;
        let historical = Prior {
            return_sum: self.0.return_sum - old.0.return_sum + new.0.return_sum,
            best: updated(self.0.best, old.0.best, new.0.best)?,
            ..self.0
        };
        let current = Forward {
            return_sum: self.2.return_sum - old.2.return_sum + new.2.return_sum,
            mass: self.2.mass - old.2.mass + new.2.mass,
            best: updated(self.2.best, old.2.best, new.2.best)?,
            mode: updated(self.2.mode, old.2.mode, new.2.mode)?,
        };
        Some(Self(historical, high, current))
    }

    fn reply(self) -> Self::Reply {
        [self.0.reply(), self.1.reply(), self.2.reply()]
    }
}

#[derive(Default, Clone, Copy)]
pub struct Separate(Together);

impl Summary for Separate {
    type Reply = [Decision; 3];
    const PASSES: usize = 3;

    fn encode(t: Terms) -> u8 {
        t.code()
    }

    fn scan(codes: &[u8], prices: &[u8]) -> Self {
        let prior = Prior::scan(codes, prices);
        let mut max = Maximum::default();
        for (i, (&c, &q)) in codes.iter().zip(prices).enumerate() {
            max = max.merge(Maximum::leaf((c & 7) + 6 * ((c >> 3) & 3), q, i));
        }
        let forward = Forward::scan(codes, prices);
        Self(Together(prior, max, forward))
    }

    fn leaf(c: u8, price: u8, i: usize) -> Self {
        Self(Together::leaf(c, price, i))
    }

    fn merge(self, other: Self) -> Self {
        Self(self.0.merge(other.0))
    }

    fn reply(self) -> Self::Reply {
        self.0.reply()
    }
}
