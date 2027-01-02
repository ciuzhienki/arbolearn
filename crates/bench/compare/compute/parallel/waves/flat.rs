//! Balanced flat Monte Carlo. Each path pays for exactly H transitions,
//! including absorbing loops. Only its last child supplies a bootstrap value.

#![allow(clippy::too_many_arguments)]
use crate::layout::Table;
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

// A permutation of 32-bit words. Products widen before taking their low half.
#[cfg_attr(feature = "cuda", cube)]
fn mix(x: u32) -> u32 {
    let a = ((x ^ (x >> 16u32)) as u64 * 0x7feb352du64) as u32;
    let b = ((a ^ (a >> 15u32)) as u64 * 0x846ca68bu64) as u32;
    b ^ (b >> 16u32)
}

// Each path reserves draw zero for the root order. Rejection leaves a multiple
// of total equiprobable words under uniform draws. For a fixed key, the retry
// sequence is a permutation, so at most skip < total words can be rejected.
#[cfg_attr(feature = "cuda", cube)]
fn ticket(seed: u32, draw: usize, total: u32) -> u32 {
    let key = seed ^ 0xa511e9b3u32 ^ ((draw as u64 + 1u64) * 0x9e3779b9u64) as u32;
    let skip = (u32::MAX - total + 1u32) % total;
    let mut word = mix(key);
    let mut retry = 0u32;
    while word < skip {
        retry += 1u32;
        word = mix(key ^ mix(retry));
    }
    word % total
}

// One thread per lane. Only the remainder needs a ranked prefix. At each
// position draw uniformly from the highest remaining prior ties, then swap.
#[cfg_attr(feature = "cuda", cube)]
fn allocate(
    lane: usize,
    paths: usize,
    depth: usize,
    width: usize,
    edges: usize,
    table: &[u32],
    roots: &[u32],
    order: &mut [u32],
) {
    let lanes = roots.len() / 2;
    let base = edges + roots[lane] as usize * width;
    for i in 0..width {
        order[lane + i * lanes] = i as u32;
    }
    for j in 0..paths % width {
        let mut best = 0u32;
        let mut ties = 0u32;
        for i in j..width {
            let weight = table[base + order[lane + i * lanes] as usize];
            if weight > best {
                best = weight;
                ties = 0u32;
            }
            if weight == best {
                ties += 1u32;
            }
        }
        let mut rank = ticket(roots[lane + lanes], j * depth, ties);
        let target = lane + j * lanes;
        for i in j..width {
            let ix = lane + i * lanes;
            let a = order[ix];
            if table[base + a as usize] == best {
                if rank == 0u32 {
                    order[ix] = order[target];
                    order[target] = a;
                    break;
                }
                rank -= 1u32;
            }
        }
    }
}

// One thread per path. The current actor's weights already live in its table
// row. Edge rewards and the final value always use player zero's perspective.
#[cfg_attr(feature = "cuda", cube)]
fn simulate(
    id: usize,
    depth: usize,
    width: usize,
    edges: usize,
    table: &[u32],
    data: &[f64],
    roots: &[u32],
    order: &[u32],
    scores: &mut [f64],
) {
    let lanes = roots.len() / 2;
    let lane = id % lanes;
    let path = id / lanes;
    let first = order[lane + (path % width) * lanes] as usize;
    let edge = roots[lane] as usize * width + first;
    let mut score = data[edge];
    let mut state = table[edge] as usize;
    for step in 1..depth {
        let base = state * width;
        let mut total = 0u32;
        for a in 0..width {
            total += table[edges + base + a];
        }
        let mut draw = ticket(roots[lane + lanes], path * depth + step, total);
        for a in 0..width {
            let e = base + a;
            let weight = table[edges + e];
            if draw < weight {
                score += data[e];
                state = table[e] as usize;
                break;
            }
            draw -= weight;
        }
    }
    scores[id] = score + data[edges + state];
}

// Compare means without rounding a division. Scan only sampled actions.
// Tied means use the lowest original action index, independent of path order.
#[cfg_attr(feature = "cuda", cube)]
fn choose(
    lane: usize,
    paths: usize,
    width: usize,
    edges: usize,
    table: &[u32],
    roots: &[u32],
    order: &[u32],
    scores: &[f64],
    actions: &mut [u32],
) {
    let lanes = roots.len() / 2;
    let sign = if table[2 * edges + roots[lane] as usize] == 0u32 {
        1.0_f64
    } else {
        -1.0_f64
    };
    let mut best = 0u32;
    let mut best_sum = 0.0_f64;
    let mut best_count = 0usize;
    for rank in 0..width.min(paths) {
        let a = order[lane + rank * lanes];
        let mut count = paths / width;
        if rank < paths % width {
            count += 1;
        }
        let mut sum = 0.0_f64;
        for k in 0..count {
            sum += scores[lane + (rank + k * width) * lanes];
        }
        let value = sign * sum;
        let left = value * best_count as f64;
        let right = best_sum * count as f64;
        if rank == 0 || left > right || (left == right && a < best) {
            best = a;
            best_sum = value;
            best_count = count;
        }
    }
    actions[lane] = best;
}

fn inputs(t: &Table, starts: &[(u32, u32)], budget: usize, depth: usize) -> (usize, Vec<u32>) {
    let limit = u32::MAX as usize;
    assert!((1..=limit).contains(&budget) && depth > 0 && budget.is_multiple_of(depth));
    let paths = budget / depth;
    assert!((2..=256).contains(&t.width) && t.edges.is_multiple_of(t.width));
    let states = t.edges / t.width;
    assert!((1..=10_000_000).contains(&t.edges));
    assert_eq!(t.table.len(), 2 * t.edges + states);
    assert_eq!(t.data.len(), t.edges + states);
    assert!(!starts.is_empty() && starts.len() <= limit / t.width.max(paths));
    assert!(starts.iter().all(|&(s, _)| (s as usize) < states));
    let roots = starts
        .iter()
        .map(|x| x.0)
        .chain(starts.iter().map(|x| x.1))
        .collect();
    (paths, roots)
}

pub fn cpu(t: &Table, starts: &[(u32, u32)], budget: usize, depth: usize) -> Vec<u32> {
    let (paths, roots) = inputs(t, starts, budget, depth);
    let lanes = starts.len();
    let mut order = vec![0; lanes * t.width];
    let mut scores = vec![0.; lanes * paths];
    let mut actions = vec![0; lanes];
    for lane in 0..lanes {
        allocate(
            lane, paths, depth, t.width, t.edges, &t.table, &roots, &mut order,
        );
    }
    for id in 0..scores.len() {
        simulate(
            id,
            depth,
            t.width,
            t.edges,
            &t.table,
            &t.data,
            &roots,
            &order,
            &mut scores,
        );
    }
    for lane in 0..lanes {
        choose(
            lane,
            paths,
            t.width,
            t.edges,
            &t.table,
            &roots,
            &order,
            &scores,
            &mut actions,
        );
    }
    actions
}

#[cfg(feature = "cuda")]
pub use device::Flat;

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use arbolearn_device::cuda::CudaMatrix;

    #[cube(launch)]
    fn plan(
        paths: usize,
        depth: usize,
        width: usize,
        edges: usize,
        table: &[u32],
        roots: &[u32],
        order: &mut [u32],
    ) {
        let id = ABSOLUTE_POS;
        if id < roots.len() / 2 {
            allocate(id, paths, depth, width, edges, table, roots, order);
        }
    }

    #[cube(launch)]
    fn paths_kernel(
        depth: usize,
        width: usize,
        edges: usize,
        table: &[u32],
        data: &[f64],
        roots: &[u32],
        order: &[u32],
        scores: &mut [f64],
    ) {
        let id = ABSOLUTE_POS;
        if id < scores.len() {
            simulate(id, depth, width, edges, table, data, roots, order, scores);
        }
    }

    #[cube(launch)]
    fn reduce(
        paths: usize,
        width: usize,
        edges: usize,
        table: &[u32],
        roots: &[u32],
        order: &[u32],
        scores: &[f64],
        actions: &mut [u32],
    ) {
        let id = ABSOLUTE_POS;
        if id < actions.len() {
            choose(
                id, paths, width, edges, table, roots, order, scores, actions,
            );
        }
    }

    fn blocks(n: usize) -> CubeCount {
        CubeCount::Static(n.div_ceil(128) as u32, 1, 1)
    }

    pub struct Flat {
        lanes: usize,
        paths: usize,
        depth: usize,
        width: usize,
        edges: usize,
        table: CudaMatrix<u32>,
        data: CudaMatrix<f64>,
        roots: CudaMatrix<u32>,
        order: CudaMatrix<u32>,
        scores: CudaMatrix<f64>,
        actions: CudaMatrix<u32>,
    }

    impl Flat {
        pub fn new(t: &Table, starts: &[(u32, u32)], budget: usize, depth: usize) -> Self {
            let (paths, roots) = inputs(t, starts, budget, depth);
            let lanes = starts.len();
            let states = t.edges / t.width;
            assert!(t.table[..t.edges].iter().all(|&s| (s as usize) < states));
            assert!(
                t.table[t.edges..2 * t.edges]
                    .iter()
                    .all(|w| (1..=32767).contains(w))
            );
            Self {
                lanes,
                paths,
                depth,
                width: t.width,
                edges: t.edges,
                table: CudaMatrix::from_rows(1, t.table.clone(), 0).unwrap(),
                data: CudaMatrix::from_rows(1, t.data.clone(), 0).unwrap(),
                roots: CudaMatrix::from_rows(lanes, roots, 0).unwrap(),
                order: CudaMatrix::from_rows(lanes, vec![0; lanes * t.width], 0).unwrap(),
                scores: CudaMatrix::from_rows(lanes, vec![0.; lanes * paths], 0).unwrap(),
                actions: CudaMatrix::from_rows(lanes, vec![0; lanes], 0).unwrap(),
            }
        }

        pub fn bytes(&self) -> usize {
            self.lanes * (12 + 4 * self.width + 8 * self.paths)
        }

        pub fn launches() -> usize {
            3
        }

        pub fn run(&mut self) -> Vec<u32> {
            let client = self.actions.client();
            let dim = CubeDim::new_1d(128);
            let lanes = self.lanes;
            let (paths, depth, width, edges) = (self.paths, self.depth, self.width, self.edges);
            // SAFETY: private, typed matrices on one device and client. Each
            // launch has disjoint output slots per thread. Later launches read
            // those slots on the same queue. No external stream uses them.
            unsafe {
                plan::launch(
                    client,
                    blocks(lanes),
                    dim,
                    paths,
                    depth,
                    width,
                    edges,
                    self.table.arg(),
                    self.roots.arg(),
                    self.order.arg(),
                );
                paths_kernel::launch(
                    client,
                    blocks(paths * lanes),
                    dim,
                    depth,
                    width,
                    edges,
                    self.table.arg(),
                    self.data.arg(),
                    self.roots.arg(),
                    self.order.arg(),
                    self.scores.arg(),
                );
                reduce::launch(
                    client,
                    blocks(lanes),
                    dim,
                    paths,
                    width,
                    edges,
                    self.table.arg(),
                    self.roots.arg(),
                    self.order.arg(),
                    self.scores.arg(),
                    self.actions.arg(),
                );
            }
            self.actions.read().unwrap()
        }
    }
}
