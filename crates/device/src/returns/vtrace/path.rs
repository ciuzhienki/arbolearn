//! A sequence of states has one more prediction than transitions.

use super::{Error, VTraceColumns, dimensions};

impl<'a, N> VTraceColumns<'a, N> {
    /// View `steps` transitions and `steps + 1` baselines as an on-policy
    /// path. The two prediction columns borrow overlapping slices. The final
    /// baseline in each lane supplies the bootstrap for that lane.
    ///
    /// In a lane, a live transition must lead to the value in the next row.
    /// A zero discount ignores that successor, so the next row can start a
    /// new episode. For a time limit followed by a reset where those values
    /// differ, supply explicit [`Self::next_values`] and [`Self::cuts`].
    /// To correct behavior probabilities, set `target` and `behavior` on
    /// the resulting view before scanning.
    ///
    /// ```
    /// use arbolearn_device::VTraceColumns;
    /// let path = VTraceColumns::from_path(1, &[1., 2.], &[1., 1.], &[3., 4., 6.])?;
    /// assert_eq!(path.advantages(0.5, 1.)?, [0.5, 1.]);
    /// assert_eq!(path.run(0.5, 1.)?, [3.5, 5.]);
    /// # Ok::<(), arbolearn_device::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires complete rows, a positive lane count and one extra baseline
    /// row. Numeric checks still run in the scan or preparation method.
    pub fn from_path(
        lanes: usize,
        rewards: &'a [N],
        discounts: &'a [N],
        path: &'a [N],
    ) -> Result<Self, Error> {
        let n = rewards.len();
        dimensions(n, lanes)?;
        if discounts.len() != n || path.len() != n + lanes {
            return Err(Error::Dimensions);
        }
        Ok(Self {
            lanes,
            rewards,
            discounts,
            values: path.split_at(n).0,
            next_values: path.split_at(lanes).1,
            target: None,
            behavior: None,
            cuts: None,
        })
    }
}
