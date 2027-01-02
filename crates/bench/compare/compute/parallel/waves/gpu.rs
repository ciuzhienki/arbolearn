//! Replay exactly the same interval program with one thread per root or per credit.
//! Each launch is a depth barrier. The host never reads a frontier to decide its size.

use super::{
    kernel,
    layout::{Buffer, Table},
};
use arbolearn_device::cuda::CudaMatrix;
use cubecl::prelude::*;

#[cube(launch)]
fn start(lanes: usize, roots: &[u32], tree: &mut [u32]) {
    let id = ABSOLUTE_POS;
    let n = tree.len() / 5;
    if id < n {
        kernel::initialize(id, lanes, n, tree, roots);
    }
}

#[cube(launch)]
fn forward(
    level: usize,
    lanes: usize,
    width: usize,
    edges: usize,
    table: &[u32],
    roots: &[u32],
    tree: &mut [u32],
) {
    let id = ABSOLUTE_POS;
    if id < tree.len() / 5 {
        kernel::expand(id, level, lanes, width, edges, table, roots, tree);
    }
}

#[cube(launch)]
fn reverse(
    level: usize,
    lanes: usize,
    width: usize,
    edges: usize,
    c: f64,
    table: &[u32],
    data: &[f64],
    tree: &[u32],
    values: &mut [f64],
    policies: &mut [f64],
) {
    let id = ABSOLUTE_POS;
    if id < tree.len() / 5 {
        kernel::propagate(
            id, level, lanes, width, edges, c, table, data, tree, values, policies,
        );
        if level == 0 && id < lanes {
            policies[id + (width + 1) * lanes] = values[id];
        }
    }
}

// One thread owns every credit in its lane. The memory format is unchanged.
#[cube(launch)]
fn serial(
    lanes: usize,
    width: usize,
    edges: usize,
    c: f64,
    table: &[u32],
    data: &[f64],
    roots: &[u32],
    tree: &mut [u32],
    values: &mut [f64],
    policies: &mut [f64],
) {
    let lane = ABSOLUTE_POS;
    let n = tree.len() / 5;
    if lane < lanes {
        let size = n / lanes;
        for slot in 0..size {
            kernel::initialize(lane + slot * lanes, lanes, n, tree, roots);
        }
        for slot in 0..size {
            let id = lane + slot * lanes;
            let step = (tree[id + 3 * n] + tree[id + 4 * n]) as usize - 1;
            kernel::expand(id, step, lanes, width, edges, table, roots, tree);
        }
        for back in 0..size {
            let id = lane + (size - 1 - back) * lanes;
            let step = (tree[id + 3 * n] + tree[id + 4 * n]) as usize - 1;
            kernel::propagate(
                id, step, lanes, width, edges, c, table, data, &*tree, values, policies,
            );
        }
        policies[lane + (width + 1) * lanes] = values[lane];
    }
}

// Keep every root inside a separate thread block. Neither barriers nor pointers
// cross a root. Inactive slots reach exactly the same barriers as active slots.
#[cube(launch)]
fn blocked(
    lanes: usize,
    width: usize,
    edges: usize,
    height: usize,
    c: f64,
    table: &[u32],
    data: &[f64],
    roots: &[u32],
    tree: &mut [u32],
    values: &mut [f64],
    policies: &mut [f64],
) {
    let id = CUBE_POS + UNIT_POS as usize * lanes;
    let n = tree.len() / 5;
    if id < n {
        kernel::initialize(id, lanes, n, tree, roots);
    }
    sync_storage();
    for level in 0..height {
        if id < n {
            kernel::expand(id, level, lanes, width, edges, table, roots, tree);
        }
        sync_storage();
    }
    for rev in 0..height + 1 {
        if id < n {
            let level = height - rev;
            kernel::propagate(
                id, level, lanes, width, edges, c, table, data, &*tree, values, policies,
            );
            if level == 0 && id < lanes {
                policies[id + (width + 1) * lanes] = values[id];
            }
        }
        sync_storage();
    }
}

#[cube(launch)]
fn pick(width: usize, policies: &[f64], output: &mut [u32]) {
    let id = ABSOLUTE_POS;
    let lanes = output.len();
    if id < lanes {
        let mut best = 0usize;
        for a in 1..width {
            if policies[id + a * lanes] > policies[id + best * lanes] {
                best = a;
            }
        }
        output[id] = best as u32;
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    Serial,
    Waves,
    Block,
}

pub struct Gpu {
    lanes: usize,
    size: usize,
    width: usize,
    edges: usize,
    height: usize,
    table: CudaMatrix<u32>,
    data: CudaMatrix<f64>,
    roots: CudaMatrix<u32>,
    tree: CudaMatrix<u32>,
    values: CudaMatrix<f64>,
    policies: CudaMatrix<f64>,
    output: CudaMatrix<u32>,
}

fn blocks(size: usize) -> CubeCount {
    CubeCount::Static(size.div_ceil(128) as u32, 1, 1)
}

impl Gpu {
    pub fn new(t: &Table, starts: &[(u32, u32)], budget: usize) -> Self {
        let mut b = Buffer::new(t.width, budget, starts);
        // A missed write must fail the first comparison, even for a zero leaf.
        b.values.fill(f64::NAN);
        let lanes = starts.len();
        assert!(starts.iter().all(|x| (x.0 as usize) < t.edges / t.width));
        let height = super::height(t, budget);
        Self {
            lanes,
            size: budget + 1,
            width: t.width,
            edges: t.edges,
            height,
            table: CudaMatrix::from_rows(1, t.table.clone(), 0).unwrap(),
            data: CudaMatrix::from_rows(1, t.data.clone(), 0).unwrap(),
            roots: CudaMatrix::from_rows(lanes, b.roots, 0).unwrap(),
            tree: CudaMatrix::from_rows(lanes, b.tree, 0).unwrap(),
            values: CudaMatrix::from_rows(lanes, b.values, 0).unwrap(),
            policies: CudaMatrix::from_rows(lanes, vec![f64::NAN; (t.width + 2) * lanes], 0)
                .unwrap(),
            output: CudaMatrix::from_rows(lanes, vec![u32::MAX; lanes], 0).unwrap(),
        }
    }

    pub fn actions(&mut self) -> Vec<u32> {
        // SAFETY: the output has one independent slot per row. All buffers belong to this client.
        unsafe {
            pick::launch(
                self.output.client(),
                blocks(self.lanes),
                CubeDim::new_1d(128),
                self.width,
                self.policies.arg(),
                self.output.arg(),
            );
        }
        self.output.read().unwrap()
    }

    pub fn enqueue(&mut self, c: f64, mode: Mode) {
        assert!((1e-6..=1e6).contains(&c));
        let lanes = self.lanes;
        let n = lanes * self.size;
        let (width, edges) = (self.width, self.edges);
        let dim = CubeDim::new_1d(128);
        let client = self.tree.client();
        // SAFETY: all matrices belong to this device and use their declared scalar types.
        // This worker holds exclusive access to each output, queues on one client and
        // uses neither external streams nor borrowed device addresses. See README.
        unsafe {
            if mode == Mode::Block {
                assert!(self.size <= 1024);
                blocked::launch(
                    client,
                    CubeCount::Static(lanes as u32, 1, 1),
                    CubeDim::new_1d(self.size.next_multiple_of(32) as u32),
                    lanes,
                    width,
                    edges,
                    self.height,
                    c,
                    self.table.arg(),
                    self.data.arg(),
                    self.roots.arg(),
                    self.tree.arg(),
                    self.values.arg(),
                    self.policies.arg(),
                );
                return;
            }
            if mode == Mode::Serial {
                serial::launch(
                    client,
                    blocks(lanes),
                    dim,
                    lanes,
                    width,
                    edges,
                    c,
                    self.table.arg(),
                    self.data.arg(),
                    self.roots.arg(),
                    self.tree.arg(),
                    self.values.arg(),
                    self.policies.arg(),
                );
                return;
            }
            start::launch(
                client,
                blocks(n),
                dim,
                lanes,
                self.roots.arg(),
                self.tree.arg(),
            );
            for level in 0..self.height {
                forward::launch(
                    client,
                    blocks(n),
                    dim,
                    level,
                    lanes,
                    width,
                    edges,
                    self.table.arg(),
                    self.roots.arg(),
                    self.tree.arg(),
                );
            }
            for level in (0..=self.height).rev() {
                reverse::launch(
                    client,
                    blocks(n),
                    dim,
                    level,
                    lanes,
                    width,
                    edges,
                    c,
                    self.table.arg(),
                    self.data.arg(),
                    self.tree.arg(),
                    self.values.arg(),
                    self.policies.arg(),
                );
            }
        }
    }

    pub fn read(&self) -> Vec<f64> {
        self.policies.read().unwrap()
    }

    pub fn synchronize(&self) {
        self.policies.wait_pair(&self.values).unwrap();
    }

    pub fn check(&self, expected: &Buffer) -> f64 {
        let tree = self.tree.read().unwrap();
        assert_eq!(tree.len(), expected.tree.len());
        assert!(
            tree == expected.tree,
            "GPU credit slots, tags or transitions disagree"
        );
        let values = self.values.read().unwrap();
        let n = values.len() / 2;
        assert!(values[n..].iter().all(|x| x.abs() <= 1e-11));
        assert_eq!(expected.values.len(), values.len());
        let output = self.read();
        let expected_output = expected
            .policies
            .iter()
            .chain(&expected.values[..self.lanes]);
        assert_eq!(output.len(), expected.policies.len() + self.lanes);
        let mut max_error = 0.0_f64;
        for (&x, &y) in values[..n]
            .iter()
            .zip(&expected.values)
            .chain(output.iter().zip(expected_output))
        {
            let error = (x - y).abs();
            assert!(error <= 1e-10, "GPU value mismatch {x} vs {y}");
            max_error = max_error.max(error);
        }
        max_error
    }
}
