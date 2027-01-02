//! A request starts with host root identifiers and keys. Only the map and workspace persist.

use crate::{C, Table, bounds, finish, original};
use arbolearn_device::cuda::CudaMatrix;
use cubecl::prelude::*;

pub struct Device {
    lanes: usize,
    width: usize,
    capacity: usize,
    height: usize,
    edges: usize,
    table: CudaMatrix<u32>,
    data: CudaMatrix<f64>,
    tree: CudaMatrix<u32>,
    values: CudaMatrix<f64>,
    policies: CudaMatrix<f64>,
    actions: CudaMatrix<u32>,
}

impl Device {
    pub fn new(t: &Table, lanes: usize, budget: usize) -> Self {
        let (width, edges) = (t.width, t.edges);
        let states = match width {
            4 => 14113,
            32 => 8193,
            _ => panic!("unexpected width"),
        };
        assert!(matches!(lanes, 1 | 64 | 1024) && matches!(budget, 32 | 128));
        assert_eq!(edges, width * states);
        assert_eq!(
            (t.table.len(), t.data.len()),
            (2 * edges + states, edges + states)
        );
        assert!(t.table[..edges].iter().all(|&s| (s as usize) < states));
        assert!(
            t.table[edges..2 * edges]
                .iter()
                .all(|w| (1..=32767).contains(w))
        );
        let capacity = budget + 1;
        let n = lanes * capacity;
        let result = Self {
            lanes,
            width,
            capacity,
            height: bounds::height(t, budget),
            edges,
            table: CudaMatrix::from_rows(1, t.table.clone(), 0).unwrap(),
            data: CudaMatrix::from_rows(1, t.data.clone(), 0).unwrap(),
            tree: CudaMatrix::from_rows(lanes, vec![0; 5 * n], 0).unwrap(),
            values: CudaMatrix::from_rows(lanes, vec![f64::NAN; 2 * n], 0).unwrap(),
            policies: CudaMatrix::from_rows(lanes, vec![f64::NAN; (width + 2) * lanes], 0).unwrap(),
            actions: CudaMatrix::from_rows(lanes, vec![u32::MAX; lanes], 0).unwrap(),
        };
        result.tree.wait_pair(&result.actions).unwrap();
        result
    }

    pub fn bytes(&self) -> usize {
        // Count named device arrays at execution, including the two new root columns.
        let count = |(rows, cols): (usize, usize)| rows * cols;
        let words = count(self.tree.shape())
            + count(self.table.shape())
            + count(self.actions.shape())
            + 2 * self.lanes;
        let doubles =
            count(self.values.shape()) + count(self.policies.shape()) + count(self.data.shape());
        4 * words + 8 * doubles
    }

    pub fn run(&mut self, starts: &[(u32, u32)]) -> Vec<u32> {
        let lanes = self.lanes;
        assert_eq!(starts.len(), lanes);
        let states = self.edges / self.width;
        assert!(starts.iter().all(|&(s, _)| (s as usize) < states));
        let rows: Vec<u32> = starts
            .iter()
            .map(|s| s.0)
            .chain(starts.iter().map(|s| s.1))
            .collect();
        let roots = CudaMatrix::from_rows(lanes, rows, 0).unwrap();
        let client = self.tree.client();
        let blocks = CubeCount::Static(lanes as u32, 1, 1);
        let threads = CubeDim::new_1d(self.capacity.next_multiple_of(32) as u32);
        let variant = if self.width == 4 { 2 } else { 1 };
        // SAFETY: each block owns one root with capacity slots. The constructor checks all child identifiers and bounds the credit counts. Both launches use the same client. The host read waits for propagation before any input can be reused.
        unsafe {
            original::grow::launch(
                client,
                blocks.clone(),
                threads,
                lanes,
                self.width,
                self.edges,
                self.height,
                self.table.arg(),
                roots.arg(),
                self.tree.arg(),
            );
            finish::finish::launch(
                client,
                blocks,
                threads,
                lanes,
                self.width,
                self.edges,
                self.height,
                0,
                C,
                self.table.arg(),
                self.data.arg(),
                self.tree.arg(),
                self.values.arg(),
                self.policies.arg(),
                self.actions.arg(),
                self.capacity,
                variant,
            );
        }
        self.actions.read().unwrap()
    }
}
