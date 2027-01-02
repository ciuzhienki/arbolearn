//! Batched Stations inference. The six schedules share the tree, trained
//! weights, precision, output layout and action readback. No host predictor
//! supplies values to this workspace.

use crate::{
    bounds::height,
    layout::{Buffer, Table},
    model::{H, I, Model, PARAMETERS, STATES},
};
use arbolearn_device::cuda::CudaMatrix;
use cubecl::{prelude::*, server::Handle};

#[path = "device_kernel.rs"]
pub(crate) mod launch;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// All nodes of all roots in one launch.
    Tree,
    /// One launch for each position in the credit array, including roots.
    Credit,
    /// One masked batch for each populated depth or depth allowed by the bound.
    Depth,
    /// One warp claims each reached state for the current search.
    Unique,
    /// Refresh the whole map, including an exact zero in the sink.
    Table,
    /// Reuse a complete prediction table for the same model and map.
    Cached,
}

impl Mode {
    pub fn launches(self, budget: usize, depth: usize) -> usize {
        match self {
            Self::Credit => budget + 3,
            Self::Depth => depth + 3,
            Self::Cached => 2,
            _ => 3,
        }
    }

    fn base(self, n: usize) -> usize {
        match self {
            Self::Tree | Self::Credit | Self::Depth => 0,
            Self::Table | Self::Cached => n,
            Self::Unique => n + STATES,
        }
    }
}

pub struct Device {
    lanes: usize,
    size: usize,
    width: usize,
    edges: usize,
    height: usize,
    table: CudaMatrix<u32>,
    roots: CudaMatrix<u32>,
    tree: CudaMatrix<u32>,
    data: CudaMatrix<f64>,
    values: CudaMatrix<f64>,
    policies: CudaMatrix<f64>,
    actions: CudaMatrix<u32>,
    features: CudaMatrix<f32>,
    weights: CudaMatrix<f32>,
    // The raw allocation follows CubeCL's atomic buffer convention. Each
    // element is one aligned u32 and only atomic exchanges update it.
    marks: Handle,
    epoch: u32,
    ready: bool,
    last: Option<Mode>,
}

impl Device {
    pub fn new(
        t: &Table,
        starts: &[(u32, u32)],
        budget: usize,
        model: &Model,
        features: &[f32],
    ) -> Self {
        assert_eq!(t.width, 32);
        assert_eq!(t.edges, STATES * t.width);
        assert!(t.data[..t.edges].iter().all(|v| v.is_finite()));
        assert_eq!(t.table.len(), 2 * t.edges + STATES);
        assert!(t.table[2 * t.edges..].iter().all(|&x| x == 0));
        assert!(t.table[..t.edges].iter().all(|&x| (x as usize) < STATES));
        assert!(
            t.table[t.edges..2 * t.edges]
                .iter()
                .all(|w| (1..=32767).contains(w))
        );
        assert!(starts.iter().all(|&(s, _)| (s as usize) < STATES));
        assert!((1..1024).contains(&budget));
        assert_eq!(features.len(), STATES * I);
        assert_eq!(model.w1.len(), I * H);
        assert_eq!(model.b1.len(), H);
        assert_eq!(model.w2.len(), H);
        let w = model.packed();
        assert!(w.iter().chain(features).all(|x| x.is_finite()));
        let b = Buffer::new(t.width, budget, starts);
        let lanes = starts.len();
        let n = lanes * (budget + 1);
        let rows = n + 2 * STATES;
        let mut table = t.table.clone();
        table.resize(2 * t.edges + rows, 0);
        // Copy only rewards. Every initial estimate starts invalid.
        let mut data = t.data[..t.edges].to_vec();
        data.resize(t.edges + rows, f64::NAN);
        let tree = CudaMatrix::from_rows(lanes, b.tree, 0).unwrap();
        let marks = tree
            .client()
            .create_from_slice(u32::as_bytes(&vec![0u32; STATES]));
        Self {
            lanes,
            size: budget + 1,
            width: t.width,
            edges: t.edges,
            height: height(t, budget),
            table: CudaMatrix::from_rows(1, table, 0).unwrap(),
            roots: CudaMatrix::from_rows(lanes, b.roots, 0).unwrap(),
            tree,
            data: CudaMatrix::from_rows(1, data, 0).unwrap(),
            values: CudaMatrix::from_rows(lanes, b.values, 0).unwrap(),
            policies: CudaMatrix::from_rows(lanes, vec![f64::NAN; lanes * (t.width + 2)], 0)
                .unwrap(),
            actions: CudaMatrix::from_rows(lanes, vec![u32::MAX; lanes], 0).unwrap(),
            weights: CudaMatrix::from_rows(1, w, 0).unwrap(),
            features: CudaMatrix::from_rows(I, features.to_vec(), 0).unwrap(),
            marks,
            epoch: 0,
            ready: false,
            last: None,
        }
    }

    /// Fence initialization. The other arrays are on this client's queue.
    pub fn ready_inputs(&self) {
        self.features.wait_pair(&self.weights).unwrap();
        self.data.wait_pair(&self.values).unwrap();
    }

    /// Isolate allocating, staging and uploading a fresh pair after startup.
    pub fn upload(weights: Vec<f32>, features: Vec<f32>) {
        let w = CudaMatrix::from_rows(1, weights, 0).unwrap();
        let x = CudaMatrix::from_rows(I, features, 0).unwrap();
        x.wait_pair(&w).unwrap();
    }

    /// Total device payload reserved for all modes, excluding runtime overhead.
    pub fn bytes(&self) -> usize {
        let n = self.lanes * self.size;
        let rows = n + 2 * STATES;
        4 * (2 * self.edges + rows + 3 * self.lanes + 5 * n + STATES)
            + 8 * (self.edges + rows + 2 * n + (self.width + 2) * self.lanes)
            + 4 * (STATES * I + PARAMETERS)
    }

    /// Clear all results before an independent cross-check.
    pub fn poison(&mut self) {
        self.clear(false);
    }

    /// Keep only the full table after validating Mode::Table.
    pub fn poison_cached(&mut self) {
        assert!(self.ready);
        self.clear(true);
    }

    fn clear(&mut self, keep: bool) {
        let n = self.lanes * self.size;
        let count = (5 * n)
            .max(n + 2 * STATES)
            .max((self.width + 2) * self.lanes);
        self.ready = keep;
        self.last = None;
        // SAFETY: five disjoint output matrices on one client, exclusively
        // borrowed here. Each thread writes a different contiguous index.
        unsafe {
            launch::invalidate::launch(
                self.tree.client(),
                CubeCount::Static(count.div_ceil(128) as u32, 1, 1),
                CubeDim::new_1d(128),
                self.edges,
                u32::from(keep),
                self.tree.arg(),
                self.values.arg(),
                self.policies.arg(),
                self.actions.arg(),
                self.data.arg(),
            );
        }
    }

    fn project(&mut self, first: usize, rows: usize, epoch: u32, full: bool, tag: u32) {
        // SAFETY: the atomic array contains STATES aligned u32 words. The
        // device owns all arguments. Every output row has one elected writer.
        unsafe {
            launch::project::launch(
                self.tree.client(),
                CubeCount::Static(rows.div_ceil(4) as u32, 1, 1),
                CubeDim::new_1d(128),
                self.edges,
                first,
                rows,
                epoch,
                u32::from(full),
                tag,
                self.tree.arg(),
                self.features.arg(),
                self.weights.arg(),
                BufferArg::from_raw_parts(self.marks.clone(), STATES),
                self.data.arg(),
            );
        }
    }

    /// Measure the one-time cost of filling the cache without a search.
    pub fn precompute(&mut self) {
        self.project(0, STATES, 0, true, 0);
        self.data.wait_pair(&self.values).unwrap();
        self.ready = true;
        self.last = None;
    }

    pub fn run(&mut self, c: f64, mode: Mode) -> Vec<u32> {
        assert!((1e-6..=1e6).contains(&c));
        assert!(mode != Mode::Cached || self.ready);
        let lanes = self.lanes;
        let n = lanes * self.size;
        let blocks = CubeCount::Static(lanes as u32, 1, 1);
        let threads = CubeDim::new_1d(self.size.next_multiple_of(32) as u32);
        let epoch = if mode == Mode::Unique {
            self.epoch = self.epoch.checked_add(1).expect("unique epoch exhausted");
            self.epoch
        } else {
            0
        };
        // SAFETY: all buffers live on this client and no external consumer
        // accesses them. Blocks own disjoint sets of nodes and the next launch
        // reads completed writes. Each output is bound once per launch.
        unsafe {
            launch::grow::launch(
                self.tree.client(),
                blocks.clone(),
                threads,
                lanes,
                self.width,
                self.edges,
                self.height,
                self.table.arg(),
                self.roots.arg(),
                self.tree.arg(),
            );
            match mode {
                Mode::Credit => {
                    for slot in 0..self.size {
                        self.project(slot * lanes, lanes, 0, false, 0);
                    }
                }
                Mode::Depth => {
                    for depth in 0..=self.height {
                        self.project(0, n, 0, false, depth as u32 + 1);
                    }
                }
                Mode::Tree | Mode::Unique => self.project(0, n, epoch, false, 0),
                Mode::Table => self.project(0, STATES, 0, true, 0),
                Mode::Cached => {}
            }
            launch::finish::launch(
                self.tree.client(),
                blocks,
                threads,
                lanes,
                self.width,
                self.edges,
                self.height,
                mode.base(n),
                c,
                self.table.arg(),
                self.data.arg(),
                self.tree.arg(),
                self.values.arg(),
                self.policies.arg(),
                self.actions.arg(),
            );
        }
        let output = self.actions.read().unwrap();
        self.last = Some(mode);
        self.ready |= mode == Mode::Table;
        output
    }

    pub fn read(&self) -> Vec<f64> {
        assert!(self.last.is_some());
        self.policies.read().unwrap()
    }

    /// Compare all nodes and both root scalars as well as posterior masses.
    pub fn check(&self, expected: &Buffer, actions: &[u32]) -> (f64, f64) {
        assert_eq!(expected.lanes, self.lanes);
        assert!(
            self.tree.read().unwrap() == expected.tree,
            "different credit trees"
        );
        let values = self.values.read().unwrap();
        let n = self.size * self.lanes;
        assert_eq!(expected.values.len(), 2 * n);
        assert!(values[n..].iter().all(|v| v.abs() <= 1e-11));
        let nodes = error(values[..n].iter().zip(&expected.values));
        let output = self.read();
        assert_eq!(output.len(), expected.policies.len() + self.lanes);
        assert_eq!(actions.len(), self.lanes);
        for (lane, &actual) in actions.iter().enumerate() {
            let at = |a: usize| output[lane + a * self.lanes];
            let best = (1..self.width).fold(0, |best, a| if at(a) > at(best) { a } else { best });
            assert_eq!(
                actual as usize, best,
                "device action differs from its policy"
            );
        }
        let reference = expected
            .policies
            .iter()
            .chain(&expected.values[..self.lanes]);
        (nodes, error(output.iter().zip(reference)))
    }

    /// Verify the exact rows consumed by the backup against the CPU model.
    pub fn check_model(&self, reference: &Table) -> f64 {
        let mode = self.last.expect("run a search before checking predictions");
        let n = self.lanes * self.size;
        let base = self.edges + mode.base(n);
        let data = self.data.read().unwrap();
        let v = &reference.data[self.edges..];
        assert_eq!(v.len(), STATES);
        if matches!(mode, Mode::Table | Mode::Cached) {
            return error(data[base..base + STATES].iter().zip(v));
        }
        let tree = self.tree.read().unwrap();
        let states = &tree[n..2 * n];
        if mode == Mode::Unique {
            let cached = self.edges + Mode::Table.base(n);
            assert!(data[cached..cached + STATES].iter().all(|v| v.is_nan()));
            let mut reached = vec![false; STATES];
            for &s in states {
                reached[s as usize] = true;
            }
            let bytes = self.tree.client().read_one(self.marks.clone()).unwrap();
            let marked = u32::from_bytes(&bytes).iter().map(|&x| x == self.epoch);
            assert!(marked.eq(reached.iter().copied()));
            return error(
                (0..STATES)
                    .filter(|&s| reached[s])
                    .map(|s| (&data[base + s], &v[s])),
            );
        }
        error(
            data[base..base + n]
                .iter()
                .zip(states.iter().map(|&s| &v[s as usize])),
        )
    }
}

fn error<'a>(pairs: impl Iterator<Item = (&'a f64, &'a f64)>) -> f64 {
    pairs.fold(0.0, |e, (a, b)| {
        let diff = (a - b).abs();
        assert!(diff.is_finite(), "missing or nonfinite value");
        e.max(diff)
    })
}
