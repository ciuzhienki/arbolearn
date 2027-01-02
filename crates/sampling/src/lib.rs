//! Draw from integer weights without rounding a probability first.
//!
//! Use [`index`] for equally likely slots or [`VisitSampler`] for a row of counts. To multiply those counts by expensive, bounded scores, call [`VisitSampler::posterior`], evaluate the requested slots together, and return their scores to [`Posterior::finish`].
//!
//! The caller supplies [`RandomBits`]. Exact sampling assumes independent uniform words. A fixed sequence of words is useful for replay.
//!
//! ```
//! use arbolearn_sampling::{VisitSampler, count_ratio};
//!
//! let visits: VisitSampler = [1, 0, 3].into_iter().collect();
//! let mut tape = [0, u64::MAX].into_iter();
//! let mut bits = || tape.next().unwrap();
//! assert_eq!(visits.draw(&mut bits), Some(0));
//! assert_eq!(visits.draw(&mut bits), Some(2));
//! assert_eq!(visits.probability(2), count_ratio(3, 4));
//! ```

#![forbid(unsafe_code)]

mod posterior;
mod ratio;
mod visits;

pub use posterior::Posterior;
pub use ratio::count_ratio;
pub use visits::VisitSampler;

/// A stream of independent uniform words. A closure returning `u64` also implements this trait.
pub trait RandomBits {
    /// Return the next 64 bits. Sampling can request additional words after a rejection.
    fn next_u64(&mut self) -> u64;
}

impl<F: FnMut() -> u64> RandomBits for F {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self()
    }
}

/// Sample uniformly from `0..n`. A zero bound returns `None` without advancing the stream.
///
/// ```
/// use arbolearn_sampling::index;
///
/// let mut words = [0, u64::MAX].into_iter();
/// let mut bits = || words.next().unwrap();
/// assert_eq!(index(&mut bits, 0), None);
/// assert_eq!(index(&mut bits, 3), Some(2));
/// assert_eq!(words.next(), None);
/// ```
#[inline]
pub fn index(rng: &mut impl RandomBits, n: usize) -> Option<usize> {
    (n != 0).then(|| below(rng, n))
}

// The high half selects a bucket. Reject low halves below 2^64 mod n so that each bucket has the same number of accepted words.
#[inline]
fn below(rng: &mut impl RandomBits, n: usize) -> usize {
    let n = n as u64;
    loop {
        let product = u128::from(rng.next_u64()) * u128::from(n);
        let low = product as u64;
        if low >= n || low >= n.wrapping_neg() % n {
            return (product >> 64) as usize;
        }
    }
}

// Keep the original stream order for both widths. For a wide bound the mask covers the smallest power of two at least as large as n.
fn rank(n: u128, rng: &mut impl RandomBits) -> u128 {
    debug_assert_ne!(n, 0);
    if let Ok(size) = usize::try_from(n) {
        return below(rng, size) as u128;
    }
    let mask = u128::MAX >> (n - 1).leading_zeros();
    loop {
        let bits = (u128::from(rng.next_u64()) << 64) | u128::from(rng.next_u64());
        let candidate = bits & mask;
        if candidate < n {
            return candidate;
        }
    }
}

#[cfg(test)]
mod tests;
