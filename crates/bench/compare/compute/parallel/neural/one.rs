//! One Bellman backup for all 32 actions of each Stations root. A fixed table
//! supplies rewards and successors. Only the successor value needs a model.

use crate::{layout::Table, model::Model};

const ACTIONS: usize = 32;

fn choose(t: &Table, starts: &[(u32, u32)], value: impl Fn(usize) -> f64) -> Vec<u32> {
    assert_eq!(t.width, ACTIONS);
    starts
        .iter()
        .map(|&(s, _)| {
            assert_eq!(t.table[2 * t.edges + s as usize], 0);
            let base = s as usize * ACTIONS;
            let score = |a| {
                let e = base + a;
                t.data[e] + value(t.table[e] as usize)
            };
            let mut best = 0;
            let mut top = score(0);
            for a in 1..ACTIONS {
                let q = score(a);
                if q > top {
                    best = a;
                    top = q;
                }
            }
            best as u32
        })
        .collect()
}

/// CPU with precomputed V in the table.
pub fn cpu(t: &Table, starts: &[(u32, u32)]) -> Vec<u32> {
    choose(t, starts, |s| t.data[t.edges + s])
}

/// CPU with one model evaluation per live successor, including repeats.
pub fn online(t: &Table, starts: &[(u32, u32)], m: &Model, x: &[f32]) -> Vec<u32> {
    choose(t, starts, |s| m.value(x, s))
}

#[cfg(feature = "cuda")]
pub use gpu::Planner;

#[cfg(feature = "cuda")]
mod gpu {
    use super::*;
    use crate::{
        device::launch,
        model::{H, I, PARAMETERS, STATES},
    };
    use arbolearn_device::cuda::CudaMatrix;
    use cubecl::{prelude::*, server::Handle};

    // One lane per original action. The second reduction selects the first
    // maximum even across warps that evaluated different actions.
    #[cube]
    fn pick(root: usize, score: f64, q: &mut [f64], actions: &mut [u32]) {
        let lane = UNIT_POS_PLANE;
        q[root * ACTIONS + lane as usize] = score;
        let peak = plane_max(score);
        let first = plane_min(select(score == peak, lane, 32u32));
        if lane == 0 {
            actions[root] = first;
        }
    }

    // One 256-thread block per root. Each of eight warps evaluates four
    // successors with the exact same predictor as the tree schedules.
    #[cube(launch)]
    fn direct(
        roots: &[u32],
        children: &[u32],
        rewards: &[f64],
        x: &[f32],
        w: &[f32],
        q: &mut [f64],
        actions: &mut [u32],
    ) {
        let root = CUBE_POS;
        let warp = UNIT_POS as usize / 32;
        let mut row: Shared<[f64]> = Shared::new_slice(ACTIONS);
        for k in 0..4usize {
            let a = warp + 8 * k;
            let e = roots[root] as usize * ACTIONS + a;
            let s = children[e] as usize;
            let mut v = 0.0_f64;
            if s < STATES - 1 {
                v = launch::predict(s, x, w);
            }
            if UNIT_POS_PLANE == 0 {
                row[a] = rewards[e] + v;
            }
            sync_plane();
        }
        sync_cube();
        if warp == 0 {
            pick(root, row[UNIT_POS_PLANE as usize], q, actions);
        }
    }

    // All 32 lanes of a warp enter together and write one value.
    #[cube]
    fn write_value(s: usize, x: &[f32], w: &[f32], values: &mut [f64]) {
        let mut v = 0.0_f64;
        if s < STATES - 1 {
            v = launch::predict(s, x, w);
        }
        if UNIT_POS_PLANE == 0 {
            values[s] = v;
        }
    }

    #[cube(launch)]
    fn fill(x: &[f32], w: &[f32], values: &mut [f64]) {
        let s = ABSOLUTE_POS / 32;
        if s < STATES {
            write_value(s, x, w, values);
        }
    }

    // One warp per (root, action) pair. Elect on the successor identifier,
    // including transpositions from different roots. As in the tree kernel,
    // broadcast only after lane zero has rejoined the warp. Duplicate warps
    // need no spin wait. The next launch is the first consumer of these values.
    #[cube(launch)]
    fn reached(
        epoch: u32,
        roots: &[u32],
        children: &[u32],
        x: &[f32],
        w: &[f32],
        marks: &[Atomic<u32>],
        values: &mut [f64],
    ) {
        let slot = ABSOLUTE_POS / 32;
        let root = slot / ACTIONS;
        if root < roots.len() {
            let e = roots[root] as usize * ACTIONS + slot % ACTIONS;
            let s = children[e] as usize;
            let mut old = 0u32;
            if UNIT_POS_PLANE == 0 {
                old = marks[s].exchange(epoch);
            }
            sync_plane();
            if plane_shuffle(old, 0u32) != epoch {
                write_value(s, x, w, values);
            }
        }
    }

    #[cube(launch)]
    fn lookup(
        roots: &[u32],
        children: &[u32],
        rewards: &[f64],
        values: &[f64],
        q: &mut [f64],
        actions: &mut [u32],
    ) {
        let root = ABSOLUTE_POS / 32;
        if root < roots.len() {
            let e = roots[root] as usize * ACTIONS + UNIT_POS_PLANE as usize;
            pick(root, rewards[e] + values[children[e] as usize], q, actions);
        }
    }

    #[cube(launch)]
    fn clear(all: u32, q: &mut [f64], actions: &mut [u32], values: &mut [f64], unique: &mut [f64]) {
        let id = ABSOLUTE_POS;
        if id < q.len() {
            q[id] = f64::NAN;
        }
        if id < actions.len() {
            actions[id] = u32::MAX;
        }
        if all != 0u32 && id < STATES {
            values[id] = f64::NAN;
            unique[id] = f64::NAN;
        }
    }

    #[derive(Clone, Copy)]
    enum Source {
        Direct,
        Unique,
        Full,
    }

    pub struct Planner {
        lanes: usize,
        roots: CudaMatrix<u32>,
        children: CudaMatrix<u32>,
        rewards: CudaMatrix<f64>,
        x: CudaMatrix<f32>,
        w: CudaMatrix<f32>,
        values: CudaMatrix<f64>,
        q: CudaMatrix<f64>,
        actions: CudaMatrix<u32>,
        unique: CudaMatrix<f64>,
        marks: Handle,
        epoch: u32,
        ready: bool,
        last: Option<Source>,
    }

    impl Planner {
        pub fn new(t: &Table, starts: &[(u32, u32)], m: &Model, x: &[f32]) -> Self {
            let lanes = starts.len();
            assert!((1..=65536).contains(&lanes));
            assert_eq!(t.width, ACTIONS);
            assert_eq!(t.edges, ACTIONS * STATES);
            assert!(t.data[..t.edges].iter().all(|v| v.is_finite()));
            assert!(starts.iter().all(|&(s, _)| (s as usize) < STATES));
            assert!(t.table[2 * t.edges..].iter().all(|&actor| actor == 0));
            assert!(t.table[..t.edges].iter().all(|&s| (s as usize) < STATES));
            assert_eq!(x.len(), I * STATES);
            assert_eq!(m.w1.len(), I * H);
            assert_eq!(m.b1.len(), H);
            assert_eq!(m.w2.len(), H);
            let w = m.packed();
            assert!(x.iter().chain(&w).all(|a| a.is_finite()));
            let states = starts.iter().map(|&(s, _)| s).collect();
            let roots = CudaMatrix::from_rows(1, states, 0).unwrap();
            let marks = roots
                .client()
                .create_from_slice(u32::as_bytes(&vec![0u32; STATES]));
            Self {
                lanes,
                roots,
                children: CudaMatrix::from_rows(ACTIONS, t.table[..t.edges].to_vec(), 0).unwrap(),
                rewards: CudaMatrix::from_rows(ACTIONS, t.data[..t.edges].to_vec(), 0).unwrap(),
                x: CudaMatrix::from_rows(I, x.to_vec(), 0).unwrap(),
                w: CudaMatrix::from_rows(1, w, 0).unwrap(),
                values: CudaMatrix::from_rows(1, vec![f64::NAN; STATES], 0).unwrap(),
                q: CudaMatrix::from_rows(ACTIONS, vec![f64::NAN; lanes * ACTIONS], 0).unwrap(),
                actions: CudaMatrix::from_rows(1, vec![u32::MAX; lanes], 0).unwrap(),
                unique: CudaMatrix::from_rows(1, vec![f64::NAN; STATES], 0).unwrap(),
                marks,
                epoch: 0,
                ready: false,
                last: None,
            }
        }

        pub fn ready_inputs(&self) {
            self.x.wait_pair(&self.w).unwrap();
            self.values.wait_pair(&self.rewards).unwrap();
        }

        pub fn check_unfilled(&self) {
            assert!(self.values.read().unwrap().iter().all(|v| v.is_nan()));
        }

        /// Device payload for all schedules. Count both f64 value arrays and
        /// one u32 mark per state. Exclude the direct block's shared memory.
        pub fn bytes(&self) -> usize {
            12 * ACTIONS * STATES
                + 4 * (I * STATES + PARAMETERS)
                + (8 + 8 + 4) * STATES
                + (8 + 8 * ACTIONS) * self.lanes
        }

        /// Invalidate Q and actions while retaining a warm table.
        pub fn poison(&mut self) {
            self.clear(false);
        }

        /// Invalidate all outputs and both value arrays before checking a fresh
        /// search. Marks and the monotone epoch survive both kinds of reset.
        pub fn poison_all(&mut self) {
            self.clear(true);
        }

        fn clear(&mut self, all: bool) {
            let count = (self.lanes * ACTIONS).max(if all { STATES } else { 0 });
            if all {
                self.ready = false;
            }
            self.last = None;
            // SAFETY: each thread owns one slot in each private output.
            unsafe {
                clear::launch(
                    self.q.client(),
                    CubeCount::Static(count.div_ceil(128) as u32, 1, 1),
                    CubeDim::new_1d(128),
                    u32::from(all),
                    self.q.arg(),
                    self.actions.arg(),
                    self.values.arg(),
                    self.unique.arg(),
                );
            }
        }

        /// One launch, 32 evaluations per root with live successors.
        pub fn run(&mut self) -> Vec<u32> {
            // SAFETY: one block per root, all arguments on the owning client.
            // Each block exclusively writes its action and the associated Q row.
            unsafe {
                direct::launch(
                    self.q.client(),
                    CubeCount::Static(self.lanes as u32, 1, 1),
                    CubeDim::new_1d(256),
                    self.roots.arg(),
                    self.children.arg(),
                    self.rewards.arg(),
                    self.x.arg(),
                    self.w.arg(),
                    self.q.arg(),
                    self.actions.arg(),
                );
            }
            self.last = Some(Source::Direct);
            self.actions.read().unwrap()
        }

        /// Two launches. L roots issue 32L atomic exchanges and pay for one
        /// evaluation per distinct live successor in this batch. Read 4L bytes
        /// of actions after the lookup. Never refresh or consult the full table.
        pub fn unique(&mut self) -> Vec<u32> {
            // Mark zero means never seen. Stop before wraparound can turn an
            // old value into a hit, even after intervening poison calls.
            self.epoch = self.epoch.checked_add(1).expect("unique epoch exhausted");
            // SAFETY: marks has STATES aligned u32 words. Successors are
            // checked in new(). One warp owns each written value. Both launches
            // share the client and finish before any host read.
            unsafe {
                reached::launch(
                    self.q.client(),
                    blocks(self.lanes * ACTIONS),
                    CubeDim::new_1d(128),
                    self.epoch,
                    self.roots.arg(),
                    self.children.arg(),
                    self.x.arg(),
                    self.w.arg(),
                    BufferArg::from_raw_parts(self.marks.clone(), STATES),
                    self.unique.arg(),
                );
            }
            self.read_actions(true)
        }

        fn enqueue_table(&mut self) {
            // SAFETY: one warp writes each state on this client's queue.
            unsafe {
                fill::launch(
                    self.q.client(),
                    blocks(STATES),
                    CubeDim::new_1d(128),
                    self.x.arg(),
                    self.w.arg(),
                    self.values.arg(),
                );
            }
        }

        /// One launch and a fence to measure filling the entire cache in isolation.
        pub fn precompute(&mut self) {
            self.enqueue_table();
            self.values.wait_pair(&self.rewards).unwrap();
            self.ready = true;
            self.last = None;
        }

        /// Two launches. Evaluate all 8192 live states, write a zero for the
        /// sink and score 32 actions per root. Only the final action read
        /// waits, transferring four bytes per root.
        pub fn refill(&mut self) -> Vec<u32> {
            self.enqueue_table();
            self.ready = true;
            self.cached()
        }

        /// One launch, no network calls. The table must already be complete.
        pub fn cached(&mut self) -> Vec<u32> {
            assert!(self.ready);
            self.read_actions(false)
        }

        fn read_actions(&mut self, use_unique: bool) -> Vec<u32> {
            let (source, values) = if use_unique {
                (Source::Unique, &self.unique)
            } else {
                (Source::Full, &self.values)
            };
            self.last = Some(source);
            // SAFETY: the previous kernel on this queue initialized every
            // requested value. Each warp exclusively owns its output row.
            unsafe {
                lookup::launch(
                    self.q.client(),
                    blocks(self.lanes),
                    CubeDim::new_1d(128),
                    self.roots.arg(),
                    self.children.arg(),
                    self.rewards.arg(),
                    values.arg(),
                    self.q.arg(),
                    self.actions.arg(),
                );
            }
            self.actions.read().unwrap()
        }

        /// Validate all 32 scores and the first maximum. Also verify the set
        /// claimed in this epoch or the complete table after a refresh.
        pub fn check(&self, t: &Table, starts: &[(u32, u32)]) -> f64 {
            assert_eq!(self.lanes, starts.len());
            let mut worst = 0.0_f64;
            let compare = |value: f64, state: usize| {
                let diff = (value - t.data[t.edges + state]).abs();
                assert!(diff.is_finite(), "missing or nonfinite state estimate");
                diff
            };
            match self.last.expect("run a decision before checking") {
                Source::Unique => {
                    let mut reached = vec![false; STATES];
                    for &(s, _) in starts {
                        let base = s as usize * ACTIONS;
                        for &child in &t.table[base..base + ACTIONS] {
                            reached[child as usize] = true;
                        }
                    }
                    let bytes = self.q.client().read_one(self.marks.clone()).unwrap();
                    let marked = u32::from_bytes(&bytes).iter().map(|&m| m == self.epoch);
                    assert!(marked.eq(reached.iter().copied()));
                    let values = self.unique.read().unwrap();
                    assert_eq!(values.len(), STATES);
                    for (s, &v) in values.iter().enumerate() {
                        if reached[s] {
                            worst = worst.max(compare(v, s));
                        }
                    }
                }
                Source::Full => {
                    let values = self.values.read().unwrap();
                    assert_eq!(values.len(), STATES);
                    for (s, &v) in values.iter().enumerate() {
                        worst = worst.max(compare(v, s));
                    }
                }
                Source::Direct => {}
            }
            let q = self.q.read().unwrap();
            let actions = self.actions.read().unwrap();
            for (root, &(s, _)) in starts.iter().enumerate() {
                let row = &q[root * ACTIONS..][..ACTIONS];
                let mut best = 0;
                for a in 0..ACTIONS {
                    let e = s as usize * ACTIONS + a;
                    let expected = t.data[e] + t.data[t.edges + t.table[e] as usize];
                    let diff = (row[a] - expected).abs();
                    assert!(diff.is_finite(), "missing or nonfinite action score");
                    worst = worst.max(diff);
                    if row[a] > row[best] {
                        best = a;
                    }
                }
                assert_eq!(actions[root], best as u32);
            }
            worst
        }
    }

    // A 128-thread block holds four complete warps.
    fn blocks(rows: usize) -> CubeCount {
        CubeCount::Static(rows.div_ceil(4) as u32, 1, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn every_edge_is_scored_and_the_first_best_action_wins() {
        let mut table = Table::new(3, ACTIONS);
        let mut edges = [(1, 1, 0.); ACTIONS];
        edges[0] = (32767, 2, 1.); // highest prior and reward, lowest continuation
        edges[7] = (1, 1, 0.5);
        edges[24] = (3, 1, 0.5);
        table.row(0, 0, 0., &edges);
        table.data[table.edges + 1] = 1.;
        let starts = [(0, 0), (0, u32::MAX)];
        let calls = Cell::new(0);
        let result = choose(&table, &starts, |s| {
            calls.set(calls.get() + 1);
            table.data[table.edges + s]
        });
        assert_eq!(calls.get(), 2 * ACTIONS);
        assert_eq!(result, [7, 7]);
        assert_eq!(result, cpu(&table, &starts));
    }
}
