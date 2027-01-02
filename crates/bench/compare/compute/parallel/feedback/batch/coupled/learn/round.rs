//! Preservative sparsification with exact inclusion on supplied binary64 entries.
mod integer;
use arbolearn::rng::Rng;
use integer::{Mean, Weight};

#[derive(Clone, Copy)]
enum Part {
    Positive,
    Negative,
    Either,
}

impl Part {
    fn takes(self, x: f64) -> bool {
        match self {
            Self::Positive => x > 0.,
            Self::Negative => x < 0.,
            Self::Either => x != 0.,
        }
    }
}

// x = significand * 2^(unit(x)-1074). Ignore the sign.
fn unit(x: f64) -> usize {
    (((x.to_bits() >> 52) as usize) & 2047).saturating_sub(1)
}

fn weight<const L: usize>(x: f64, n: usize, base: usize) -> Weight<L> {
    let raw = x.abs().to_bits();
    let mantissa = raw - ((unit(x) as u64) << 52);
    Weight::shifted(u128::from(mantissa) * n as u128, unit(x) - base)
}

struct Lottery<const L: usize> {
    part: Part,
    base: usize,
    total: Weight<L>,
    level: Mean<L>,
    highest_light: f64,
    slots: usize,
}

impl<const L: usize> Lottery<L> {
    fn plan(values: &[f64], h: usize, base: usize, part: Part) -> Option<Option<Self>> {
        let mut top = Vec::new();
        let mut total = Weight::ZERO;
        for &x in values {
            if part.takes(x) {
                total.add(weight(x, 1, base));
                top.push(x.abs());
            }
        }
        if top.len() <= h {
            return Some(None);
        }
        let compare = |x: &f64, y: &f64| y.total_cmp(x);
        top.select_nth_unstable_by(h, compare);
        top[..h].sort_unstable_by(compare);
        for (j, &y) in top[..h].iter().enumerate() {
            let slots = h - j;
            if weight(y, slots, base).less(total) {
                return Some(Some(Self {
                    part,
                    base,
                    total,
                    level: total.mean(slots, base)?,
                    highest_light: y,
                    slots,
                }));
            }
            total = total.minus(weight(y, 1, base));
        }
        unreachable!()
    }

    fn apply(self, values: &mut [f64], head: u64, rng: &mut Rng) {
        let mut rank = self.total.quantile(head, rng);
        let start = rank;
        let magnitude = self.level.draw(rng);
        let mut used = 0;
        for x in values {
            if self.part.takes(*x) && x.abs() <= self.highest_light {
                let span = weight(*x, self.slots, self.base);
                if rank.less(span) {
                    *x = magnitude.copysign(*x);
                    used += 1;
                    rank = self.total.minus(span.minus(rank));
                } else {
                    *x = 0.;
                    rank = rank.minus(span);
                }
            }
        }
        assert!(rank == start && used == self.slots);
    }
}

fn limited<const L: usize>(
    values: &mut [f64],
    h: usize,
    split: bool,
    base: usize,
    rng: &mut Rng,
) -> Option<()> {
    if split {
        let a = Lottery::<L>::plan(values, h, base, Part::Positive)?;
        let b = Lottery::<L>::plan(values, h, base, Part::Negative)?;
        if a.is_some() || b.is_some() {
            let heads = [rng.next_u64(), rng.next_u64()];
            for (draw, head) in [a, b].into_iter().zip(heads) {
                if let Some(lottery) = draw {
                    lottery.apply(values, head, rng);
                }
            }
        }
    } else if let Some(draw) = Lottery::<L>::plan(values, h, base, Part::Either)? {
        draw.apply(values, rng.next_u64(), rng);
    }
    Some(())
}

/// The allowance h is per sign for split, and a common limit otherwise.
/// Return whether the full exponent range was used. Rejections are atomic.
pub fn thin(values: &mut [f64], h: usize, split: bool, rng: &mut Rng) -> Option<bool> {
    if h == 0 {
        return None;
    }
    let (mut min, mut max, mut count) = (2045, 0, 0usize);
    for &x in values.iter() {
        if !x.is_finite() {
            return None;
        }
        if x != 0. {
            min = min.min(unit(x));
            max = max.max(unit(x));
            count += 1;
        }
    }
    if count <= h {
        return Some(false);
    }
    // Full bound: 2,045 shifts plus 53 significant and at most 64 length bits.
    let large = max - min + 53 + (usize::BITS - (count - 1).leading_zeros()) as usize > 128;
    if large {
        limited::<34>(values, h, split, min, rng)?;
    } else {
        limited::<2>(values, h, split, min, rng)?;
    }
    Some(large)
}
