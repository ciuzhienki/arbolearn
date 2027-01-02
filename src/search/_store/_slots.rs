//! Edge-to-slot lookup for out-of-order visits. A wide node reserves a directory, then one page per touched group of edges.

use super::NONE;

const PAGE: u32 = 32;
const PAGED: u32 = PAGE * PAGE;

/// Length of the flat table or of the directory of page offsets.
fn entries(width: u32) -> u32 {
    if width < PAGED {
        width
    } else {
        width.div_ceil(PAGE)
    }
}

/// The absent table means the slots form a prefix in edge order. Its caller checks the prefix length.
#[inline]
pub(super) fn lookup(arena: &[u32], table: u32, width: u32, edge: u32) -> Option<u32> {
    if table == NONE {
        return Some(edge);
    }
    if edge >= width {
        return None;
    }
    let pos = if width < PAGED {
        table + edge
    } else {
        let page = *arena.get((table + edge / PAGE) as usize)?;
        if page == NONE {
            return None;
        }
        page + edge % PAGE
    };
    arena
        .get(pos as usize)
        .copied()
        .filter(|&slot| slot != NONE)
}

/// Materialize the previous prefix only on the first gap. Directory offsets and slot numbers share one arena.
fn create(arena: &mut Vec<u32>, width: u32, prefix: u32) -> Option<u32> {
    let table = u32::try_from(arena.len()).ok()?;
    let end = table.checked_add(entries(width))?;
    if width < PAGED {
        arena.extend(0..prefix);
        arena.resize(end as usize, NONE);
    } else {
        let pages = prefix.div_ceil(PAGE);
        let last = end.checked_add(pages.checked_mul(PAGE)?)?;
        arena.extend((0..pages).map(|i| end + i * PAGE));
        arena.resize(end as usize, NONE);
        arena.extend(0..prefix);
        arena.resize(last as usize, NONE);
    }
    Some(table)
}

/// Record a new edge, returning the table offset to store on its node.
pub(super) fn insert(
    arena: &mut Vec<u32>,
    mut table: u32,
    width: u32,
    edge: u32,
    slot: u32,
) -> Option<u32> {
    if table == NONE {
        if edge == slot {
            return Some(NONE);
        }
        table = create(arena, width, slot)?;
    }
    let pos = if width < PAGED {
        table + edge
    } else {
        let index = (table + edge / PAGE) as usize;
        let mut page = *arena.get(index)?;
        if page == NONE {
            page = u32::try_from(arena.len()).ok()?;
            arena.resize(page.checked_add(PAGE)? as usize, NONE);
            *arena.get_mut(index)? = page;
        }
        page + edge % PAGE
    };
    *arena.get_mut(pos as usize)? = slot;
    Some(table)
}

/// The directory and its pages may be interleaved with data for discarded nodes.
pub(super) fn relocate(src: &[u32], dst: &mut Vec<u32>, table: u32, width: u32) -> Option<u32> {
    if table == NONE {
        return Some(NONE);
    }
    let start = u32::try_from(dst.len()).ok()?;
    let entries = src.get(table as usize..(table + entries(width)) as usize)?;
    dst.extend_from_slice(entries);
    if width >= PAGED {
        for (i, &page) in entries.iter().enumerate() {
            if page != NONE {
                let offset = u32::try_from(dst.len()).ok()?;
                *dst.get_mut(start as usize + i)? = offset;
                dst.extend_from_slice(src.get(page as usize..(page + PAGE) as usize)?);
            }
        }
    }
    Some(start)
}
