//! Exact nonnegative weights in a common dyadic unit.
use arbolearn::rng::Rng;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Weight<const L: usize>([u64; L]);

impl<const L: usize> Weight<L> {
    pub(super) const ZERO: Self = Self([0; L]);

    pub(super) fn shifted(value: u128, shift: usize) -> Self {
        let mut out = Self::ZERO;
        let word = shift / 64;
        let offset = shift % 64;
        let low = value << offset;
        out.0[word] = low as u64;
        if low >> 64 != 0 {
            out.0[word + 1] = (low >> 64) as u64;
        }
        if offset > 0 {
            let high = (value >> (128 - offset)) as u64;
            if high != 0 {
                out.0[word + 2] = high;
            }
        }
        out
    }

    pub(super) fn add(&mut self, other: Self) {
        let mut carry = 0;
        for (a, b) in self.0.iter_mut().zip(other.0) {
            let sum = u128::from(*a) + u128::from(b) + carry;
            *a = sum as u64;
            carry = sum >> 64;
        }
        assert_eq!(carry, 0);
    }

    pub(super) fn minus(mut self, other: Self) -> Self {
        let mut borrow = false;
        for (a, b) in self.0.iter_mut().zip(other.0) {
            let (v, p) = a.overflowing_sub(b);
            let (u, q) = v.overflowing_sub(u64::from(borrow));
            *a = u;
            borrow = p || q;
        }
        assert!(!borrow);
        self
    }

    pub(super) fn less(self, rhs: Self) -> bool {
        self.0.iter().rev().lt(rhs.0.iter().rev())
    }

    fn bits(self) -> usize {
        let top = self.0.iter().rposition(|&w| w != 0).unwrap();
        64 * (top + 1) - self.0[top].leading_zeros() as usize
    }

    fn high(self, shift: usize) -> u128 {
        let word = shift / 64;
        let offset = shift % 64;
        let mut top = u128::from(self.0[word] >> offset);
        if word + 1 < L {
            top |= u128::from(self.0[word + 1]) << (64 - offset);
        }
        if offset > 0 && word + 2 < L {
            top |= u128::from(self.0[word + 2]) << (128 - offset);
        }
        top
    }

    pub(super) fn rank(self, rng: &mut Rng) -> Self {
        let top = (self.bits() - 1) / 64;
        let mask = u64::MAX >> self.0[top].leading_zeros();
        loop {
            let mut sample = Self::ZERO;
            for v in &mut sample.0[..=top] {
                *v = rng.next_u64();
            }
            sample.0[top] &= mask;
            if sample.less(self) {
                return sample;
            }
        }
    }

    // A uniform head fixes the leading quantile independently of earlier tail lengths.
    // Dividing head * self + rank by 2^64 discards exactly the low limb.
    pub(super) fn quantile(self, head: u64, rng: &mut Rng) -> Self {
        let tail = self.rank(rng);
        let mut out = Self::ZERO;
        let mut carry = 0;
        for j in 0..L {
            let v = u128::from(head) * u128::from(self.0[j]) + u128::from(tail.0[j]) + carry;
            if j > 0 {
                out.0[j - 1] = v as u64;
            }
            carry = v >> 64;
        }
        out.0[L - 1] = carry as u64;
        out
    }

    /// Bracket (self / h) * 2^(base-1074) between consecutive finite floats.
    pub(super) fn mean(self, h: usize, base: usize) -> Option<Mean<L>> {
        let mut exponent = self.bits() - (usize::BITS - h.leading_zeros()) as usize;
        if self.less(Self::shifted(h as u128, exponent)) {
            exponent -= 1;
        }
        let shift = exponent.saturating_sub(52);
        let mantissa = self.high(shift) / h as u128;
        let quantum = Self::shifted(h as u128, shift);
        let residue = self.minus(Self::shifted(h as u128 * mantissa, shift));
        assert!(residue.less(quantum));
        let unit = base + shift;
        if unit > 2045 {
            return None;
        }
        assert!(unit == 0 || mantissa >= 1 << 52);
        let lower = ((unit as u64) << 52) + mantissa as u64;
        if lower + u64::from(residue != Self::ZERO) > f64::MAX.to_bits() {
            return None;
        }
        Some(Mean {
            lower,
            quantum,
            residue,
        })
    }
}

pub(super) struct Mean<const L: usize> {
    lower: u64,
    quantum: Weight<L>,
    residue: Weight<L>,
}

impl<const L: usize> Mean<L> {
    pub(super) fn draw(&self, rng: &mut Rng) -> f64 {
        let up = self.residue != Weight::ZERO && self.quantum.rank(rng).less(self.residue);
        f64::from_bits(self.lower + u64::from(up))
    }
}
