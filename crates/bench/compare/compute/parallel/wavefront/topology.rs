//! A private instrument on CPU trees. No public changes to the planner.

use super::{dims, node_at};

// A vertex stores the physical identifiers of itself and its parent, and whether the existing implementation may use the row of mutable weights.
#[derive(Clone, Copy)]
struct Vertex {
    id: usize,
    parent: usize,
    writes: bool,
}

fn rounds(vertices: &[Vertex], width: usize, shared: bool) -> usize {
    let mut end = vertices.len();
    let mut count = 0;
    while end > 0 {
        let window = &vertices[end.saturating_sub(width)..end];
        let parent = window.iter().map(|v| v.parent).max().unwrap();
        let mut taken = 0;
        let mut written = false;
        for v in window.iter().rev() {
            if v.id <= parent || (shared && written && v.writes) {
                break;
            }
            written |= v.writes;
            taken += 1;
        }
        assert!(taken > 0);
        // Direct edge check, independent of the maximum-parent rule.
        let lo = end - taken;
        assert!(vertices[lo..end].iter().all(|v| v.parent < vertices[lo].id));
        if !shared && taken < width && lo > 0 {
            assert!(
                vertices[lo..end]
                    .iter()
                    .any(|v| v.parent == vertices[lo - 1].id)
            );
        }
        end = lo;
        count += 1;
    }
    count
}

pub(crate) fn inspect(header: &[u32], tree: &[u32], sizes: &[u32], out: &mut Vec<[usize; 10]>) {
    let d = dims(header);
    assert_eq!(sizes.len(), d.b);
    assert!(d.depth > 1);
    let mut depth = vec![usize::MAX; d.n];
    for (row, &expanded) in sizes.iter().enumerate() {
        let mut vertices = Vec::with_capacity(expanded as usize);
        let mut height = 0;
        let mut used = 0;
        let mut prior = row;
        depth[row] = 0;
        for i in 1..=expanded as usize {
            let id = node_at(d, tree, row, i);
            let parent = tree[id + d.n] as usize;
            assert!(id > prior && parent < id);
            assert_eq!(depth[id], usize::MAX);
            assert!(
                parent == row
                    || vertices
                        .binary_search_by_key(&parent, |v: &Vertex| v.id)
                        .is_ok()
            );
            depth[id] = depth[parent] + 1;
            height = height.max(depth[id]);
            let writes = id < d.edges && tree[id + 4 * d.n] > 1 && tree[id + 5 * d.n] != 0;
            used += usize::from(writes);
            vertices.push(Vertex { id, parent, writes });
            prior = id;
        }
        let full = rounds(&vertices, 32, false);
        let one = rounds(&vertices, 32, true);
        assert!((height..=one).contains(&full));
        assert!(one >= used && one <= vertices.len());
        out.push([
            vertices.len(),
            height,
            used,
            one,
            rounds(&vertices, 4, false),
            rounds(&vertices, 8, false),
            full,
            d.common,
            d.split,
            d.n,
        ]);
    }
}
