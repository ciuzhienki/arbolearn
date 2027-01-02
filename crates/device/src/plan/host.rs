//! Dispatch independent blocks across CPU workers in caller order.

use super::{
    Batch, Config, Error, Group, Output, PackedTable, Plan, Precision, Root, Rows, Start, at_offset,
};

// A GPU coalesces reads across rows. On a CPU a full batch makes a single tree stride over unrelated cache lines. Use a small working set per thread.
pub(crate) const CPU_ROWS: usize = 8;

pub(crate) fn cpu<T: Output>(
    table: &PackedTable<impl Precision>,
    roots: &[Root],
    config: Config,
    workers: usize,
    solve: impl Fn(&mut Plan, Group<'_>, usize) -> Result<T, Error> + Sync,
) -> Result<T, Error> {
    cpu_blocks(table, roots, config, workers, CPU_ROWS, true, solve)
}

pub(crate) fn cpu_blocks<T: Output>(
    table: &PackedTable<impl Precision>,
    roots: &[Root],
    config: Config,
    workers: usize,
    rows: usize,
    shared: bool,
    solve: impl Fn(&mut Plan, Group<'_>, usize) -> Result<T, Error> + Sync,
) -> Result<T, Error> {
    if workers == 0 || rows == 0 {
        return Err(Error::Config);
    }
    let mut batch = Batch::new(table, roots, config)?;
    let map = if shared {
        batch.compact::<T>(table.states, roots)
    } else {
        Rows::default()
    };
    solve_batch(&batch, workers, rows, &map, solve)
        .map_err(|error| map.error(error))
        .map(|out| map.restore(out))
}

fn solve_batch<T: Output>(
    batch: &Batch,
    workers: usize,
    rows: usize,
    map: &Rows,
    solve: impl Fn(&mut Plan, Group<'_>, usize) -> Result<T, Error> + Sync,
) -> Result<T, Error> {
    let n = batch.starts.len();
    let workers = crate::workers::Workers::new(workers.min(n));
    let width = n.div_ceil(workers.limit).min(rows);
    let solve_group = |(index, starts): (usize, &[Start])| {
        let offset = index * width;
        let group = Group { rows: map, offset };
        solve(&mut batch.pack(starts)?, group, starts.len()).map_err(|e| at_offset(e, offset))
    };
    let mut groups = batch.starts.chunks(width).enumerate();
    if groups.len() == 1 {
        return solve_group((0, &batch.starts));
    }
    if workers.limit == 1 {
        let mut result = T::allocate(n, batch.shape.actions, batch.shape.players);
        for group in groups {
            result.append_group(solve_group(group)?);
        }
        return Ok(result);
    }

    // Dynamic assignment keeps skewed budgets busy. Each thread writes into a separate slot. Reading slots in input order also fixes the first reported error.
    let mut slots: Vec<_> = (0..groups.len()).map(|_| Err(Error::Dimensions)).collect();
    workers.each(groups.by_ref().zip(&mut slots), |(group, slot)| {
        *slot = solve_group(group);
    });
    let mut result = T::allocate(n, batch.shape.actions, batch.shape.players);
    for group in slots {
        result.append_group(group?);
    }
    Ok(result)
}
