//! Squared-distance clustering and incremental updates for fixed feature vectors.

use super::{FitError, Learner};
use crate::{
    rng::Rng,
    root::{mean_step, ranked_argmax},
};

#[cfg(test)]
mod tests;

const MAX_PASSES: usize = 256;

/// K-means with one feature vector and a sample count per cluster.
///
/// Fit on the training partition only. Distances use the caller's units.
/// Standardize unrelated coordinates on training data first. A close
/// match in observation space alone does not imply similar returns.
///
/// [`KMeans::fit`] reassigns all rows at each iteration. [`Learner::update`]
/// assigns a whole batch against the previous centers, then includes it
/// in the running means. It reports mean squared distance before the update.
/// Repeated online passes count a row once per pass.
///
/// ```
/// use arbolearn::{learning::{FitError, KMeans, Learner}, rng::Rng};
/// let rows = [[-1., 0.], [1., 0.], [-1., 0.], [1., 0.]];
/// let mut model = KMeans::fit(&rows, 2, &mut Rng::new(3))?;
/// let (cluster, distance) = model.predict([1., 0.5])?;
/// assert_eq!(distance, 0.25);
/// assert_eq!(model.update(&[&[1., 0.5]])?, distance);
/// assert_eq!(model.clusters()[cluster].1, 3);
/// # Ok::<(), FitError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct KMeans<const N: usize> {
    clusters: Vec<([f64; N], u64)>,
}

fn distance<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum()
}

impl<const N: usize> KMeans<N> {
    /// Initialize with k-means++ and run Lloyd iterations to stable
    /// assignments. The first seed is a uniform row. Subsequent draws
    /// weight each row by its squared distance to the closest seed.
    /// An empty cluster keeps its last center with a count of zero.
    ///
    /// This is a local fit. Row order and seed can affect the result.
    /// Each pass takes O(rows × clusters × N) work. Temporary storage
    /// is proportional to the row count and the size of the model.
    ///
    /// # Errors
    ///
    /// Rejects an empty sample, zero feature width or cluster count,
    /// fewer distinct points than clusters, non-finite coordinates or
    /// distances, and failure to stabilize within 256 assignment passes.
    pub fn fit(rows: &[[f64; N]], clusters: usize, rng: &mut Rng) -> Result<Self, FitError> {
        if rows.is_empty() {
            return Err(FitError::Empty);
        }
        if N == 0 || clusters == 0 || clusters > rows.len() {
            return Err(FitError::Dimensions);
        }
        if rows.iter().flatten().any(|v| !v.is_finite()) {
            return Err(FitError::NonFinite);
        }
        let mut model = Self::seed(rows, clusters, rng)?;
        let mut assigned = vec![usize::MAX; rows.len()];
        let mut next = model.clone();
        for _ in 0..MAX_PASSES {
            for ((center, n), (old, _)) in next.clusters.iter_mut().zip(&model.clusters) {
                *center = *old;
                *n = 0;
            }
            let mut changed = false;
            for (&row, id) in rows.iter().zip(&mut assigned) {
                let (winner, _) = model.predict(row)?;
                changed |= winner != *id;
                *id = winner;
                next.include(winner, row)?;
            }
            if !changed {
                return Ok(model);
            }
            std::mem::swap(&mut model, &mut next);
        }
        Err(FitError::NoConvergence)
    }

    fn seed(rows: &[[f64; N]], count: usize, rng: &mut Rng) -> Result<Self, FitError> {
        let mut clusters = Vec::with_capacity(count);
        let mut nearest = vec![f64::INFINITY; rows.len()];
        let mut index = rng.index(rows.len()).ok_or(FitError::Empty)?;
        loop {
            let center = *rows.get(index).ok_or(FitError::Dimensions)?;
            clusters.push((center, 0));
            if clusters.len() == count {
                return Ok(Self { clusters });
            }
            for (loss, row) in nearest.iter_mut().zip(rows) {
                let d = distance(&center, row);
                if !d.is_finite() {
                    return Err(FitError::NonFinite);
                }
                *loss = loss.min(d);
            }
            index = rng
                .weighted_index(nearest.iter().copied())
                .ok_or(FitError::Dimensions)?;
        }
    }

    /// Return the nearest center's index and **squared** distance.
    /// The first center in storage order wins a tie.
    ///
    /// # Errors
    ///
    /// Rejects a non-finite feature or squared distance.
    pub fn predict(&self, row: [f64; N]) -> Result<(usize, f64), FitError> {
        // Score each possible assignment by negative distortion, retaining
        // positive cost as the payoff. This is a complete depth-one decision.
        ranked_argmax(self.clusters.iter().enumerate().map(|(id, (center, _))| {
            let d = distance(&row, center);
            (id, -d, d)
        }))
        .map_err(|_| FitError::NonFinite)
    }

    /// Centers and sample counts in prediction order. Save both to resume
    /// incremental updates. IDs belong to this fit and can change on refit.
    #[must_use]
    pub fn clusters(&self) -> &[([f64; N], u64)] {
        &self.clusters
    }

    /// Resume from a snapshot or provide initial centers with zero counts.
    ///
    /// # Errors
    ///
    /// Requires at least one center, a positive width, and finite coordinates.
    pub fn from_clusters(clusters: Vec<([f64; N], u64)>) -> Result<Self, FitError> {
        if N == 0 || clusters.is_empty() {
            return Err(FitError::Dimensions);
        }
        if clusters
            .iter()
            .any(|(x, _)| !x.iter().all(|v| v.is_finite()))
        {
            return Err(FitError::NonFinite);
        }
        Ok(Self { clusters })
    }

    fn include(&mut self, id: usize, row: [f64; N]) -> Result<(), FitError> {
        let (center, n) = self.clusters.get_mut(id).ok_or(FitError::Dimensions)?;
        *n = n.checked_add(1).ok_or(FitError::Dimensions)?;
        if *n == 1 {
            *center = row;
        } else {
            for (old, x) in center.iter_mut().zip(row) {
                *old = mean_step(*old, x, *n).0;
            }
        }
        Ok(())
    }
}

impl<const N: usize> Learner<[f64; N]> for KMeans<N> {
    type Error = FitError;
    type Report = f64;

    /// # Errors
    ///
    /// Empty batches, non-finite distances, and count overflow leave
    /// the model unchanged.
    fn update(&mut self, batch: &[&[f64; N]]) -> Result<f64, FitError> {
        if batch.is_empty() {
            return Err(FitError::Empty);
        }
        let mut next = self.clone();
        let mut loss = 0.;
        for (i, &&row) in batch.iter().enumerate() {
            let (id, d) = self.predict(row)?;
            next.include(id, row)?;
            loss = mean_step(loss, d, i as u64 + 1).0;
        }
        *self = next;
        Ok(loss)
    }
}
