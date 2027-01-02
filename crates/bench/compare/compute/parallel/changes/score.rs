//! Scores are exact integer ticks. A smaller loss wins, then the first slot.

#[derive(Clone, Copy)]
pub struct Row<'a> {
    pub targets: &'a [u8],
    pub weights: &'a [u8],
    pub prior: (u16, u16),
}

#[inline]
fn loss<const MATCH: bool>(x: u8, d: u8) -> u8 {
    if MATCH { x.abs_diff(d) } else { x.max(d) }
}

#[inline]
fn key(loss: u8, i: usize) -> u16 {
    u16::from(15 - loss) << 9 | (511 - i as u16)
}

// Ranks include the original slot. Removed ranks belong to the previous row so the current maximum dominates them.
fn update<T: Ord>(current: T, removed: T, added: T) -> Option<T> {
    if current > removed {
        Some(current.max(added))
    } else if added >= current {
        Some(added)
    } else {
        None
    }
}

pub trait Answer: Default + Copy {
    const THREE: bool;

    fn item<const MATCH: bool>(x: u8, d: u8, p: u8, i: usize) -> Self;
    fn merge(self, other: Self) -> Self;
    fn replace(self, old: Self, new: Self) -> Option<Self>;
    fn finish(self, prior: (u16, u16)) -> Self;

    fn scan<const MATCH: bool>(row: Row<'_>, input: &[u8]) -> Self {
        let mut a = Self::default();
        for (i, ((&x, &d), &p)) in input.iter().zip(row.targets).zip(row.weights).enumerate() {
            a = a.merge(Self::item::<MATCH>(x, d, p, i));
        }
        a.finish(row.prior)
    }

    fn blocks<const MATCH: bool>(row: Row<'_>, input: &[u8]) -> Self;

    fn rebuild<const MATCH: bool>(row: Row<'_>, input: &[u8]) -> Self {
        if Self::THREE {
            Self::scan::<MATCH>(row, input)
        } else {
            Self::blocks::<MATCH>(row, input)
        }
    }
}

// Encode loss and local slot in a single byte before the horizontal minimum.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn select<const MATCH: bool>(x: &[u8; 16], d: &[u8; 16]) -> u8 {
    use std::arch::aarch64::{vabdq_u8, vld1q_u8, vmaxq_u8, vminvq_u8, vorrq_u8, vshlq_n_u8};
    const SLOTS: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    // Safety follows from 16 readable bytes per array and the target feature guard.
    unsafe {
        let (a, b, slots) = (
            vld1q_u8(x.as_ptr()),
            vld1q_u8(d.as_ptr()),
            vld1q_u8(SLOTS.as_ptr()),
        );
        let c = if MATCH {
            vabdq_u8(a, b)
        } else {
            vmaxq_u8(a, b)
        };
        vminvq_u8(vorrq_u8(vshlq_n_u8::<4>(c), slots))
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline]
fn select<const MATCH: bool>(x: &[u8; 16], d: &[u8; 16]) -> u8 {
    (0..16)
        .map(|k| loss::<MATCH>(x[k], d[k]) << 4 | k as u8)
        .min()
        .unwrap()
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Best(pub u16);

impl Answer for Best {
    const THREE: bool = false;

    #[inline]
    fn item<const MATCH: bool>(x: u8, d: u8, _: u8, i: usize) -> Self {
        Self(key(loss::<MATCH>(x, d), i))
    }

    #[inline]
    fn merge(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }

    fn replace(self, old: Self, new: Self) -> Option<Self> {
        update(self.0, old.0, new.0).map(Self)
    }

    fn finish(self, _: (u16, u16)) -> Self {
        self
    }

    // A complete vector can be read at once. A zero loss certifies an optimal prefix.
    fn blocks<const MATCH: bool>(row: Row<'_>, input: &[u8]) -> Self {
        let mut minimum = 16;
        let mut index = 0;
        let (xs, tail) = input.as_chunks::<16>();
        let (ds, end) = row.targets.as_chunks::<16>();
        for (block, (x, d)) in xs.iter().zip(ds).enumerate() {
            let item = select::<MATCH>(x, d);
            let low = item >> 4;
            if low < minimum {
                index = 16 * block + usize::from(item & 15);
                if low == 0 {
                    return Self(key(0, index));
                }
                minimum = low;
            }
        }
        for (i, (&x, &d)) in tail.iter().zip(end).enumerate() {
            let cost = loss::<MATCH>(x, d);
            if cost < minimum {
                index = 16 * xs.len() + i;
                minimum = cost;
                if cost == 0 {
                    break;
                }
            }
        }
        Self(key(minimum, index))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Three {
    pub best: u16,
    pub prior_loss: u16,
    pub prior_mass: u16,
    pub prior_mode: u16,
    pub forward_loss: u32,
    pub forward_mass: u32,
    pub forward_mode: u32,
}

impl Answer for Three {
    const THREE: bool = true;

    #[inline]
    fn item<const MATCH: bool>(x: u8, d: u8, p: u8, i: usize) -> Self {
        let l = loss::<MATCH>(x, d);
        let mass = u32::from(p) << (15 - l);
        Self {
            best: key(l, i),
            prior_loss: u16::from(l) * u16::from(p),
            forward_loss: u32::from(l) * mass,
            forward_mass: mass,
            forward_mode: mass << 9 | (511 - i as u32),
            ..Self::default()
        }
    }

    #[inline]
    fn merge(self, other: Self) -> Self {
        Self {
            best: self.best.max(other.best),
            prior_loss: self.prior_loss + other.prior_loss,
            forward_loss: self.forward_loss + other.forward_loss,
            forward_mass: self.forward_mass + other.forward_mass,
            forward_mode: self.forward_mode.max(other.forward_mode),
            ..Self::default()
        }
    }

    fn replace(self, old: Self, new: Self) -> Option<Self> {
        Some(Self {
            best: update(self.best, old.best, new.best)?,
            prior_loss: self.prior_loss - old.prior_loss + new.prior_loss,
            forward_loss: self.forward_loss - old.forward_loss + new.forward_loss,
            forward_mass: self.forward_mass - old.forward_mass + new.forward_mass,
            forward_mode: update(self.forward_mode, old.forward_mode, new.forward_mode)?,
            ..self
        })
    }

    fn finish(self, prior: (u16, u16)) -> Self {
        Self {
            prior_mass: prior.0,
            prior_mode: prior.1,
            ..self
        }
    }

    // Keep four independent accumulators to allow vector instructions for variable shifts.
    fn blocks<const MATCH: bool>(row: Row<'_>, input: &[u8]) -> Self {
        let (xs, tail) = input.as_chunks::<4>();
        let (ds, end) = row.targets.as_chunks::<4>();
        let (ps, extra) = row.weights.as_chunks::<4>();
        let mut a = [Self::default(); 4];
        for (block, ((x, d), p)) in xs.iter().zip(ds).zip(ps).enumerate() {
            for k in 0..4 {
                a[k] = a[k].merge(Self::item::<MATCH>(x[k], d[k], p[k], block * 4 + k));
            }
        }
        let mut total = a[0].merge(a[1]).merge(a[2].merge(a[3]));
        for (i, ((&x, &d), &p)) in tail.iter().zip(end).zip(extra).enumerate() {
            total = total.merge(Self::item::<MATCH>(x, d, p, 4 * xs.len() + i));
        }
        total.finish(row.prior)
    }
}
