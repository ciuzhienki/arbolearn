//! Device buffers persist across calls. All methods use the same integer generation and action transfer.

use crate::{
    C, Panel, finish, kernel, max_diff,
    model::{I, Model, PARAMETERS, STATES},
    original,
};
use arbolearn_device::cuda::CudaMatrix;
use cubecl::{prelude::*, server::Handle};

// Ordinary rule tables retain the actor and prediction of every state. The original network kernel instead looks up the newly computed predictions.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn global(
    lanes: usize,
    width: usize,
    edges: usize,
    height: usize,
    c: f64,
    table: &[u32],
    data: &[f64],
    tree: &[u32],
    values: &mut [f64],
    policies: &mut [f64],
    actions: &mut [u32],
) {
    let root = CUBE_POS;
    let id = root + UNIT_POS as usize * lanes;
    let n = tree.len() / 5;
    for rev in 0..height + 1 {
        if id < n {
            kernel::propagate(
                id,
                height - rev,
                lanes,
                width,
                edges,
                c,
                table,
                data,
                tree,
                values,
                policies,
            );
        }
        sync_storage();
    }
    if UNIT_POS == 0 {
        let mut best = 0usize;
        for a in 1..width {
            if policies[root + a * lanes] > policies[root + best * lanes] {
                best = a;
            }
        }
        policies[root + (width + 1) * lanes] = values[root];
        actions[root] = best as u32;
    }
}

#[cube(launch)]
fn reset(actions: &mut [u32]) {
    let i = ABSOLUTE_POS;
    if i < actions.len() {
        actions[i] = u32::MAX;
    }
}

#[cube(launch)]
fn clear(
    keep: u32,
    tree: &mut [u32],
    values: &mut [f64],
    policies: &mut [f64],
    actions: &mut [u32],
) {
    let i = ABSOLUTE_POS;
    if keep == 0u32 && i < tree.len() {
        tree[i] = 0u32;
    }
    if i < values.len() {
        values[i] = f64::NAN;
    }
    if i < policies.len() {
        policies[i] = f64::NAN;
    }
    if i < actions.len() {
        actions[i] = u32::MAX;
    }
}

struct Network {
    x: CudaMatrix<f32>,
    w: CudaMatrix<f32>,
    marks: Handle,
    epoch: u32,
}

pub struct Device {
    pub bytes: usize,
    lanes: usize,
    width: usize,
    edges: usize,
    capacity: usize,
    height: usize,
    t: CudaMatrix<u32>,
    data: CudaMatrix<f64>,
    roots: CudaMatrix<u32>,
    tree: CudaMatrix<u32>,
    values: CudaMatrix<f64>,
    policies: CudaMatrix<f64>,
    actions: CudaMatrix<u32>,
    net: Option<Network>,
    ready: bool,
}

impl Device {
    pub fn new(p: &Panel, model: &Model) -> Self {
        let b = &p.reference;
        let src = &p.map.table;
        let lanes = b.lanes;
        let edges = src.edges;
        let width = src.width;
        let capacity = p.budget + 1;
        assert!(matches!(capacity, 33 | 129) && matches!(width, 4 | 32));
        let n = lanes * capacity;
        let mut table = src.table.clone();
        let mut data = src.data.clone();
        assert_eq!(table.len(), 2 * edges + edges / width);
        assert_eq!(data.len(), edges + edges / width);
        assert!(table[..edges].iter().all(|&s| (s as usize) < edges / width));
        assert!(
            table[edges..2 * edges]
                .iter()
                .all(|p| (1..=32767).contains(p))
        );
        assert!(data.iter().all(|x| x.is_finite()));
        let tree = CudaMatrix::from_rows(lanes, vec![0u32; 5 * n], 0).unwrap();
        let mut bytes = 36 * n + lanes * (12 + 8 * (width + 2));
        let net = p.features.as_ref().map(|x| {
            let w = model.packed();
            assert_eq!(
                (edges, x.len(), w.len()),
                (32 * STATES, STATES * I, PARAMETERS)
            );
            assert!(x.iter().chain(&w).all(|v| v.is_finite()));
            assert!(table[2 * edges..].iter().all(|&actor| actor == 0));
            let rows = n + 2 * STATES;
            table.resize(2 * edges + rows, 0);
            data.truncate(edges);
            data.resize(edges + rows, f64::NAN);
            bytes += 4 * (x.len() + w.len() + STATES);
            Network {
                x: CudaMatrix::from_rows(I, x.clone(), 0).unwrap(),
                w: CudaMatrix::from_rows(1, w, 0).unwrap(),
                marks: tree
                    .client()
                    .create_from_slice(u32::as_bytes(&vec![0u32; STATES])),
                epoch: 0,
            }
        });
        bytes += 4 * table.len() + 8 * data.len();
        let device = Self {
            bytes,
            lanes,
            width,
            edges,
            capacity,
            height: p.height,
            t: CudaMatrix::from_rows(1, table, 0).unwrap(),
            data: CudaMatrix::from_rows(1, data, 0).unwrap(),
            tree,
            net,
            ready: false,
            roots: CudaMatrix::from_rows(lanes, b.roots.clone(), 0).unwrap(),
            values: CudaMatrix::from_rows(lanes, vec![f64::NAN; 2 * n], 0).unwrap(),
            policies: CudaMatrix::from_rows(lanes, vec![f64::NAN; lanes * (width + 2)], 0).unwrap(),
            actions: CudaMatrix::from_rows(lanes, vec![u32::MAX; lanes], 0).unwrap(),
        };
        device.data.wait_pair(&device.policies).unwrap();
        device
    }

    pub fn reset_actions(&mut self) {
        // SAFETY: the guarded lanes cover the action column once. The read fences this launch before the clock starts.
        unsafe {
            reset::launch(
                self.tree.client(),
                CubeCount::Static(self.lanes.div_ceil(128) as u32, 1, 1),
                CubeDim::new_1d(128),
                self.actions.arg(),
            );
        }
        let actions = self.actions.read().unwrap();
        assert_eq!(actions.len(), self.lanes);
        assert!(actions.iter().all(|&a| a == u32::MAX));
    }

    pub fn poison(&mut self, keep: bool) {
        let n = self.lanes * self.capacity;
        if keep {
            assert!(self.ready);
        } else {
            self.ready = false;
        }
        let threads = CubeDim::new_1d(128);
        let client = self.tree.client();
        // SAFETY: each slot has one writer. Tables of local values are immutable. The neural workspace owns additional slots for the predictions to invalidate.
        unsafe {
            if !keep && self.net.is_some() {
                let count = (5 * n).max(n + 2 * STATES);
                original::invalidate::launch(
                    client,
                    CubeCount::Static(count.div_ceil(128) as u32, 1, 1),
                    threads,
                    self.edges,
                    0,
                    self.tree.arg(),
                    self.values.arg(),
                    self.policies.arg(),
                    self.actions.arg(),
                    self.data.arg(),
                );
            } else {
                clear::launch(
                    client,
                    CubeCount::Static((5 * n).div_ceil(128) as u32, 1, 1),
                    threads,
                    u32::from(keep),
                    self.tree.arg(),
                    self.values.arg(),
                    self.policies.arg(),
                    self.actions.arg(),
                );
            }
        }
    }

    pub fn run(&mut self, variant: &str, complete: bool) -> Vec<u32> {
        let lanes = self.lanes;
        let capacity = self.capacity;
        let n = lanes * capacity;
        let blocks = CubeCount::Static(lanes as u32, 1, 1);
        let threads = CubeDim::new_1d(capacity.next_multiple_of(32) as u32);
        let client = self.tree.client();
        let base = if self.net.is_some() { n + STATES } else { 0 };
        // SAFETY: one block owns each root. The dimension checks in new bound every slot, table index and 32-bit address. Reusing the same device queue orders generation, optional prediction, and the reverse pass. Only the first warp to claim a state writes its prediction.
        unsafe {
            if complete {
                original::grow::launch(
                    client,
                    blocks.clone(),
                    threads,
                    lanes,
                    self.width,
                    self.edges,
                    self.height,
                    self.t.arg(),
                    self.roots.arg(),
                    self.tree.arg(),
                );
                if let Some(net) = &mut self.net {
                    net.epoch = net.epoch.checked_add(1).expect("epoch limit");
                    original::project::launch(
                        client,
                        CubeCount::Static(n.div_ceil(4) as u32, 1, 1),
                        CubeDim::new_1d(128),
                        self.edges,
                        0,
                        n,
                        net.epoch,
                        0,
                        0,
                        self.tree.arg(),
                        net.x.arg(),
                        net.w.arg(),
                        BufferArg::from_raw_parts(net.marks.clone(), STATES),
                        self.data.arg(),
                    );
                }
                self.ready = true;
            }
            assert!(self.ready);
            if variant == "g" && self.net.is_some() {
                original::finish::launch(
                    client,
                    blocks,
                    threads,
                    lanes,
                    self.width,
                    self.edges,
                    self.height,
                    base,
                    C,
                    self.t.arg(),
                    self.data.arg(),
                    self.tree.arg(),
                    self.values.arg(),
                    self.policies.arg(),
                    self.actions.arg(),
                );
            } else if variant == "g" {
                global::launch(
                    client,
                    blocks,
                    threads,
                    lanes,
                    self.width,
                    self.edges,
                    self.height,
                    C,
                    self.t.arg(),
                    self.data.arg(),
                    self.tree.arg(),
                    self.values.arg(),
                    self.policies.arg(),
                    self.actions.arg(),
                );
            } else {
                let code = match variant {
                    "s" => 0,
                    "w" if self.width == 32 => 1,
                    "a" => 2,
                    _ => panic!("variant"),
                };
                finish::finish::launch(
                    client,
                    blocks,
                    threads,
                    lanes,
                    self.width,
                    self.edges,
                    self.height,
                    base,
                    C,
                    self.t.arg(),
                    self.data.arg(),
                    self.tree.arg(),
                    self.values.arg(),
                    self.policies.arg(),
                    self.actions.arg(),
                    capacity,
                    code,
                );
            }
        }
        self.actions.read().unwrap()
    }

    pub fn check(&self, p: &Panel, actions: &[u32]) -> [f64; 4] {
        let n = self.lanes * self.capacity;
        let expected = &p.reference;
        let tree = self.tree.read().unwrap();
        assert!(tree == expected.tree);
        let v = self.values.read().unwrap();
        assert_eq!(v.len(), 2 * n);
        let diff = max_diff(v[..n].iter(), expected.values.iter());
        let mass = v[n..].iter().copied().fold(0f64, |a, x| {
            assert!(x.is_finite() && x >= 0.);
            a.max(x)
        });
        let y = self.policies.read().unwrap();
        assert_eq!(y.len(), expected.policies.len() + self.lanes);
        let out = max_diff(
            y.iter(),
            expected
                .policies
                .iter()
                .chain(&expected.values[..self.lanes]),
        );
        assert_eq!(actions.len(), self.lanes);
        for (j, &action) in actions.iter().enumerate() {
            let at = |a: usize| y[j + a * self.lanes];
            let best = (1..self.width).fold(0, |b, a| if at(a) > at(b) { a } else { b });
            assert_eq!(action as usize, best);
        }
        let mut prediction = 0f64;
        if let Some(net) = &self.net {
            let bytes = self.tree.client().read_one(net.marks.clone()).unwrap();
            let marks = u32::from_bytes(&bytes);
            let mut reached = vec![false; STATES];
            for &s in &tree[n..2 * n] {
                reached[s as usize] = true;
            }
            assert!(
                marks
                    .iter()
                    .map(|x| *x == net.epoch)
                    .eq(reached.iter().copied())
            );
            let data = self.data.read().unwrap();
            let base = self.edges + n + STATES;
            let truth = &p.map.table.data[self.edges..];
            for s in (0..STATES).filter(|&s| reached[s]) {
                let error = (data[base + s] - truth[s]).abs();
                assert!(error.is_finite());
                prediction = prediction.max(error);
            }
        }
        assert!(prediction <= 1e-6 && diff <= 1e-9 && out <= 1e-9 && mass <= 1e-11);
        [prediction, diff, out, mass]
    }
}
