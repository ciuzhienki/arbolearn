//! Validate a snapshot independently of the rule that will read it.

use super::{Error, TargetColumns, dimensions};

// Check the original value before replacing disabled slots in an owned upload.
fn pack_slot(slot: &mut f64, on: bool) -> f64 {
    let value = *slot;
    *slot = std::hint::select_unpredictable(on, value, f64::NEG_INFINITY);
    value
}

pub(crate) struct Support {
    pub rows: usize,
    pub min_eligible: usize,
    #[cfg(feature = "cuda")]
    pub missing_visits: Option<usize>,
}

impl Support {
    // Check the source values before masked padding turns into a sentinel.
    pub(crate) fn masked_row(
        row: usize,
        items: impl Iterator<Item = (bool, f64)>,
    ) -> Result<usize, Error> {
        Self::eligible(
            row,
            items.map(|(enabled, value)| (enabled, value.is_finite())),
        )
    }

    pub(crate) fn eligible(
        row: usize,
        items: impl Iterator<Item = (bool, bool)>,
    ) -> Result<usize, Error> {
        let mut available = 0;
        let mut valid = true;
        for (enabled, finite) in items {
            available += usize::from(enabled);
            valid &= !enabled | finite;
        }
        if !valid {
            return Err(Error::Numerical { row });
        }
        if available == 0 {
            return Err(Error::Root { row });
        }
        Ok(available)
    }

    pub fn check(
        actions: usize,
        scores: &[f64],
        visits: Option<&[u32]>,
        eligible: Option<&[bool]>,
    ) -> Result<Self, Error> {
        dimensions(actions, scores, visits, eligible)?;
        Self::scan(
            actions,
            scores.chunks_exact(actions),
            None,
            visits,
            eligible,
            |&v, _| v,
        )
    }

    // Validate the selector and critic in row order, as in RootReadout and
    // RootStaging::masked_pair. Only the owned upload buffers are modified.
    #[cfg(any(feature = "cuda", test))]
    pub fn pack(
        actions: usize,
        scores: &mut [f64],
        critic: Option<&mut [f64]>,
        visits: Option<&[u32]>,
        eligible: Option<&[bool]>,
    ) -> Result<Self, Error> {
        dimensions(actions, scores, visits, eligible)?;
        if critic.as_ref().is_some_and(|q| q.len() != scores.len()) {
            return Err(Error::Dimensions);
        }
        Self::scan(
            actions,
            scores.chunks_exact_mut(actions),
            critic,
            visits,
            eligible,
            pack_slot,
        )
    }

    fn scan<Row: IntoIterator + AsRef<[f64]>>(
        actions: usize,
        chunks: impl ExactSizeIterator<Item = Row>,
        critic: Option<&mut [f64]>,
        visits: Option<&[u32]>,
        eligible: Option<&[bool]>,
        read: impl Fn(Row::Item, bool) -> f64,
    ) -> Result<Self, Error> {
        let rows = chunks.len();
        let mut missing_visits = None;
        let mut min_eligible = actions;
        let mut critics = critic.map(|q| q.chunks_exact_mut(actions));
        let mut masks = eligible.map(|flags| flags.chunks_exact(actions));
        let mut counts = visits.map(|ns| ns.chunks_exact(actions));
        for (row, values) in chunks.enumerate() {
            let critic = critics.as_mut().and_then(Iterator::next);
            let flags = masks.as_mut().and_then(Iterator::next);
            if let Some(flags) = flags {
                let entries = values
                    .into_iter()
                    .zip(flags)
                    .map(|(item, &on)| (on, read(item, on)));
                let available = if let Some(other) = critic {
                    Self::eligible(
                        row,
                        entries.zip(other).map(|((on, score), slot)| {
                            (on, score.is_finite() & pack_slot(slot, on).is_finite())
                        }),
                    )?
                } else {
                    Self::masked_row(row, entries)?
                };
                min_eligible = min_eligible.min(available);
            } else if !values
                .as_ref()
                .iter()
                .chain(critic.as_deref().unwrap_or_default())
                .fold(true, |all, v| all & v.is_finite())
            {
                return Err(Error::Numerical { row });
            }
            if missing_visits.is_none()
                && let Some(ns) = counts.as_mut().and_then(Iterator::next)
                && match flags {
                    Some(flags) => !ns.iter().zip(flags).any(|(&n, &on)| on && n > 0),
                    None => ns.iter().all(|&n| n == 0),
                }
            {
                missing_visits = Some(row);
            }
        }

        Ok(Self {
            rows,
            min_eligible,
            #[cfg(feature = "cuda")]
            missing_visits,
        })
    }
}

impl TargetColumns {
    /// Check a table before retaining it for multiple rules. Return its row count and the smallest number of eligible actions across all rows. Visits may be zero if the caller will only use scores.
    ///
    /// # Errors
    ///
    /// The shape, eligibility and finite score checks match [`Self::from_scores`]. A rule may impose additional checks such as requiring a positive visit total.
    pub fn validate(
        actions: usize,
        scores: &[f64],
        eligible: Option<&[bool]>,
    ) -> Result<(usize, usize), Error> {
        let support = Support::check(actions, scores, None, eligible)?;
        Ok((support.rows, support.min_eligible))
    }
}
