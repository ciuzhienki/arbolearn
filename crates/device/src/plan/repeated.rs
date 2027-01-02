//! Search a repeated deterministic decision once. This is stronger than
//! sharing an edge prediction and is valid only for row-independent models.

use super::{Batch, Config, Error, Output, PackedTable, Plan, Precision, Root};

#[derive(Default)]
pub(crate) struct Rows {
    // Compact index for every caller row, and caller row of each first use.
    // Empty vectors are the identity.
    index: Vec<usize>,
    first: Vec<usize>,
}

/// Caller indices for a work group, before possibly removing duplicate roots.
#[derive(Clone, Copy)]
pub(crate) struct Group<'a> {
    pub(super) rows: &'a Rows,
    pub(super) offset: usize,
}

impl Group<'_> {
    pub(crate) fn original(self, row: usize) -> usize {
        self.rows.original(self.offset + row)
    }
}

impl Rows {
    pub(crate) fn original(&self, row: usize) -> usize {
        self.first.get(row).copied().unwrap_or(row)
    }

    pub(crate) fn error(&self, error: Error) -> Error {
        match error {
            Error::Numerical { row } => Error::Numerical {
                row: self.original(row),
            },
            Error::Transition { row } => Error::Transition {
                row: self.original(row),
            },
            Error::Root { row } => Error::Root {
                row: self.original(row),
            },
            other => other,
        }
    }

    pub(crate) fn restore<T: Output>(&self, rows: T) -> T {
        if let Some(gather) = T::GATHER
            && !self.index.is_empty()
        {
            gather(rows, &self.index)
        } else {
            rows
        }
    }
}

impl Batch {
    // Validate the full input first, including its original shape. Restrict
    // the optimization to jobs guaranteed to remove at least half the rows.
    // Each unmasked state has one deterministic candidate order and budget.
    #[allow(clippy::indexing_slicing)]
    pub(super) fn compact<T: Output>(&mut self, states: usize, roots: &[Root]) -> Rows {
        if T::GATHER.is_none()
            || states > roots.len() / 2
            || self.cfg.gumbel_scale != 0.
            || self.inputs.masked
            || roots.iter().any(|r| r.budget.is_some())
        {
            return Rows::default();
        }
        let mut ids = vec![usize::MAX; states];
        let mut index = Vec::with_capacity(roots.len());
        let mut first = Vec::with_capacity(states);
        // Retaining in first occurrence order preserves the sequence of
        // uncached expansion requests within each visit.
        self.starts.retain(|start| {
            let id = &mut ids[start.state];
            let fresh = *id == usize::MAX;
            if fresh {
                *id = first.len();
                first.push(index.len());
            }
            index.push(*id);
            fresh
        });
        Rows { index, first }
    }

    pub(super) fn blocks(&self, width: usize) -> Result<Vec<Plan>, Error> {
        self.starts.chunks(width).map(|s| self.pack(s)).collect()
    }
}

impl Plan {
    pub(crate) fn callbacks<T: Output>(
        table: &PackedTable<impl Precision>,
        roots: &[Root],
        cfg: Config,
        width: usize,
        cached: bool,
    ) -> Result<(Vec<Self>, Rows), Error> {
        let mut batch = Batch::new(table, roots, cfg)?;
        let rows = if cached {
            batch.compact::<T>(table.states, roots)
        } else {
            Rows::default()
        };
        Ok((batch.blocks(width)?, rows))
    }
}
