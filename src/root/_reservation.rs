use std::num::NonZeroU64;

/// The maximum cost of one job, deducted from a shared allowance.
///
/// Use a single unit across scheduling, prediction, and any nested searches.
/// A reservation requires no action menu or reward estimate. A costed
/// search root uses the same charge and refund when it also learns from
/// the completed job.
///
/// ```
/// use arbolearn::root::Reservation;
/// use std::num::NonZeroU64;
///
/// let mut left = 10;
/// let job = Reservation::charge(&mut left, NonZeroU64::new(8).unwrap()).unwrap();
/// // An option ended early after spending five units.
/// assert_eq!(job.settle(NonZeroU64::new(5).unwrap()), Some(3));
/// assert_eq!(left, 5);
/// ```
#[must_use = "dropping a reservation keeps the full charge"]
#[derive(Debug)]
pub struct Reservation<'a> {
    remaining: &'a mut u64,
    cost: NonZeroU64,
}

impl<'a> Reservation<'a> {
    /// Deduct the quoted cost. An unaffordable job leaves the allowance intact.
    /// Dropping the reservation spends the entire quote.
    pub fn charge(remaining: &'a mut u64, cost: NonZeroU64) -> Option<Self> {
        *remaining = remaining.checked_sub(cost.get())?;
        Some(Self { remaining, cost })
    }

    /// Amount charged before starting the job.
    #[must_use]
    pub fn cost(&self) -> NonZeroU64 {
        self.cost
    }

    /// Refund unused work and return the refund, including zero for a full charge.
    /// The job must consume at least one unit. An overrun keeps the original
    /// charge and returns `None`.
    pub fn settle(self, used: NonZeroU64) -> Option<u64> {
        let refund = self.cost.get().checked_sub(used.get())?;
        // The exclusive borrow keeps the original debit in place until settlement.
        *self.remaining += refund;
        Some(refund)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abandoned_and_overspent_jobs_keep_their_charges() {
        let mut left = 5;
        let two = NonZeroU64::new(2).unwrap();
        assert!(Reservation::charge(&mut left, two).is_some());
        let job = Reservation::charge(&mut left, two).unwrap();
        assert_eq!(job.cost(), two);
        assert_eq!(job.settle(NonZeroU64::new(3).unwrap()), None);
        assert!(Reservation::charge(&mut left, two).is_none());
        assert_eq!(left, 1);
    }

    #[test]
    fn each_valid_job_makes_progress_and_can_fund_the_next_one() {
        let mut left = u64::MAX;
        let job = Reservation::charge(&mut left, NonZeroU64::MAX).unwrap();
        assert_eq!(job.settle(NonZeroU64::MIN), Some(u64::MAX - 1));
        let rest = NonZeroU64::new(left).unwrap();
        let job = Reservation::charge(&mut left, rest).unwrap();
        assert_eq!(job.settle(rest), Some(0));
        assert_eq!(left, 0);
        assert!(Reservation::charge(&mut left, NonZeroU64::MIN).is_none());
    }
}
