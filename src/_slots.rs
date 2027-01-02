//! Uniqueness checks for batched replies and action menus.

/// Each index can be recorded once. Use one word per item at most
/// beyond the fixed scratch space. Sparse callers handle larger indices.
pub(crate) enum SlotStorage {
    Local([u64; 4]),
    Dense(Vec<u64>),
}

impl SlotStorage {
    // A partial reply can fall back one slot at a time. Cover as much
    // of the request pool as the size of this batch permits.
    #[cfg(feature = "search")]
    pub(crate) fn for_requests(domain: usize, count: usize) -> Self {
        Self::with_words(domain.div_ceil(64).min(count))
    }

    // The menu fallback sorts the entire list. Allocate a bitmap only
    // when it can cover every legal column.
    #[cfg(feature = "rl")]
    pub(crate) fn for_actions(domain: usize, count: usize) -> Self {
        let words = domain.div_ceil(64);
        Self::with_words(if words <= count { words } else { 0 })
    }

    fn with_words(words: usize) -> Self {
        let local = [0; 4];
        if words <= local.len() {
            Self::Local(local)
        } else {
            Self::Dense(vec![0; words])
        }
    }

    // Resolve the storage once for the entire batch.
    pub(crate) fn marks(&mut self) -> SlotMarks<'_> {
        SlotMarks(match self {
            Self::Local(local) => local,
            Self::Dense(bits) => bits,
        })
    }
}

pub(crate) struct SlotMarks<'a>(&'a mut [u64]);

impl SlotMarks<'_> {
    /// Return None outside the bitmap. Callers check legality separately.
    #[inline]
    pub(crate) fn insert(&mut self, slot: usize) -> Option<bool> {
        let word = self.0.get_mut(slot / 64)?;
        let mask = 1_u64 << (slot % 64);
        let previous = *word;
        *word |= mask;
        Some(previous & mask == 0)
    }
}

// Sort a copy to preserve input order for action selection and ties.
pub(crate) fn distinct_unsorted<T: Ord>(items: impl Iterator<Item = T>) -> bool {
    let mut copy: Vec<_> = items.collect();
    copy.sort_unstable();
    copy.is_sorted_by(|a, b| a < b)
}
