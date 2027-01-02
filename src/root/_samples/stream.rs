//! Exact branch means from streams and independently processed shards.

use super::{Branch, Error, SampleTotal, Utility, finite};
use std::marker::PhantomData;

#[derive(Clone)]
enum Coordinates {
    Scalar(SampleTotal),
    Vector(Box<[SampleTotal]>),
}

impl Coordinates {
    fn as_slice(&self) -> &[SampleTotal] {
        match self {
            Self::Scalar(x) => std::slice::from_ref(x),
            Self::Vector(xs) => xs,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [SampleTotal] {
        match self {
            Self::Scalar(x) => std::slice::from_mut(x),
            Self::Vector(xs) => xs,
        }
    }
}

/// Sufficient statistics for a branch of a one-decision search.
///
/// Keep one accumulator per action. A scalar starts inline. Each player
/// moves independently to a 560-byte integer accumulator when a compact
/// sum no longer suffices. Storage stays bounded regardless of visit count.
/// Use this for incremental or parallel rollouts. For a slice already in
/// memory, [`Branch::from_returns`] avoids the heap allocation.
///
/// ```
/// use arbolearn::root::{BranchSamples, Rule};
/// let mut worker = BranchSamples::new();
/// worker.observe_n(1., 3)?;
/// worker.observe(0.)?;
/// let mut left = BranchSamples::new();
/// left.observe(1.)?;
/// left.merge(&worker)?;
/// let mut right = BranchSamples::new();
/// right.observe(0.8)?;
/// let branches = [left.branch("left")?, right.branch("right")?];
/// assert_eq!(Rule::GREEDY.targets(0, branches)?.policy,
///            [("left", 0.5), ("right", 0.5)]);
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
#[derive(Clone)]
pub struct BranchSamples<U = f64> {
    sums: Coordinates,
    count: u64,
    utility: PhantomData<U>,
}

impl<U: Utility> Default for BranchSamples<U> {
    fn default() -> Self {
        Self::new()
    }
}

impl<U: Utility> BranchSamples<U> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            sums: match U::PLAYERS {
                1 => Coordinates::Scalar(SampleTotal::Repeated(0.)),
                n => Coordinates::Vector(
                    vec![SampleTotal::Repeated(0.); usize::from(n)].into_boxed_slice(),
                ),
            },
            count: 0,
            utility: PhantomData,
        }
    }

    #[must_use]
    pub fn visits(&self) -> u64 {
        self.count
    }

    /// Add one realized return.
    ///
    /// # Errors
    ///
    /// Same checks and atomicity as [`Self::observe_n`].
    pub fn observe(&mut self, value: U) -> Result<(), Error> {
        self.observe_n(value, 1)
    }

    /// Add `n` identical returns. Zero visits ignore the supplied value.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Dimensions`] for zero players or a count beyond
    /// `u64::MAX`, and [`Error::NonFinite`] for an invalid coordinate.
    /// No coordinate or count changes on error.
    pub fn observe_n(&mut self, value: U, n: u64) -> Result<(), Error> {
        if n == 0 {
            return Ok(());
        }
        let count = self.total(n)?;
        if !finite(value) {
            return Err(Error::NonFinite);
        }
        for (p, sum) in (0..U::PLAYERS).zip(self.sums.as_mut_slice()) {
            if n == 1 {
                sum.add(self.count, value.of(p));
            } else {
                sum.merge(self.count, &SampleTotal::Repeated(value.of(p)), n);
            }
        }
        self.count = count;
        Ok(())
    }

    fn total(&self, n: u64) -> Result<u64, Error> {
        if U::PLAYERS == 0 {
            return Err(Error::Dimensions);
        }
        self.count.checked_add(n).ok_or(Error::Dimensions)
    }

    /// Pool independent groups of samples of the same action. Each
    /// observation counts once, with no intermediate rounding of shard means.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Dimensions`] without changing either group for
    /// zero players or a combined count beyond `u64::MAX`.
    pub fn merge(&mut self, other: &Self) -> Result<(), Error> {
        let count = self.total(other.count)?;
        for (dst, src) in self
            .sums
            .as_mut_slice()
            .iter_mut()
            .zip(other.sums.as_slice())
        {
            dst.merge(self.count, src, other.count);
        }
        self.count = count;
        Ok(())
    }

    /// Snapshot the count and the mean of each coordinate rounded once.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoVisits`] before the first observation.
    pub fn branch<A>(&self, action: A) -> Result<Branch<A, U>, Error> {
        if self.count == 0 {
            return Err(Error::NoVisits);
        }
        // The storage has one slot per Utility player coordinate.
        #[allow(clippy::indexing_slicing)]
        let value = U::from_coordinates(|p| self.sums.as_slice()[usize::from(p)].mean(self.count));
        Ok(Branch {
            action,
            value,
            visits: self.count,
        })
    }
}

#[cfg(test)]
mod tests;
