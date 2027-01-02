//! Integer masses keep systematic quota boundaries exact on both backends.

use crate::kernel;

#[derive(Debug)]
pub struct Table {
    pub width: usize,
    pub edges: usize,
    pub table: Vec<u32>,
    pub data: Vec<f64>,
}

impl Table {
    pub fn new(states: usize, width: usize) -> Self {
        assert!((2..=256).contains(&width));
        assert!((1..=1_000_000).contains(&states) && states * width <= 10_000_000);
        let edges = states * width;
        let mut table = vec![0; 2 * edges + states];
        table[edges..2 * edges].fill(1);
        Self {
            width,
            edges,
            table,
            data: vec![0.; edges + states],
        }
    }

    pub fn row(&mut self, s: usize, actor: u32, value: f64, choices: &[(u32, u32, f64)]) {
        assert!(actor < 2 && value.abs() <= 1e6 && choices.len() == self.width);
        self.table[2 * self.edges + s] = actor;
        self.data[self.edges + s] = value;
        for (a, &(w, child, r)) in choices.iter().enumerate() {
            assert!((1..=32767).contains(&w));
            assert!((child as usize) < self.edges / self.width && r.abs() <= 1e6);
            let edge = s * self.width + a;
            self.table[edge] = child;
            self.table[self.edges + edge] = w;
            self.data[edge] = r;
        }
    }
}

#[derive(Debug)]
pub struct Output {
    pub action: usize,
    pub depth: usize,
    pub value: f64,
    pub counts: Vec<u32>,
    pub policy: Vec<f64>,
}

#[derive(Debug)]
pub struct Buffer {
    pub lanes: usize,
    pub roots: Vec<u32>,
    pub tree: Vec<u32>,
    pub values: Vec<f64>,
    pub policies: Vec<f64>,
}

impl Buffer {
    pub fn new(width: usize, budget: usize, starts: &[(u32, u32)]) -> Self {
        let lanes = starts.len();
        assert!((1..=4096).contains(&budget) && (1..=65536).contains(&lanes));
        let n = (budget + 1) * lanes;
        assert!(n <= 20_000_000);
        Self {
            lanes,
            roots: starts
                .iter()
                .map(|x| x.0)
                .chain(starts.iter().map(|x| x.1))
                .collect(),
            tree: vec![0; 5 * n],
            values: vec![0.; 2 * n],
            policies: vec![0.; (width + 1) * lanes],
        }
    }

    pub fn cpu(&mut self, t: &Table, c: f64) {
        let lanes = self.lanes;
        let n = self.tree.len() / 5;
        assert!((1e-6..=1e6).contains(&c));
        assert!(
            self.roots[..lanes]
                .iter()
                .all(|&s| (s as usize) < t.edges / t.width)
        );
        assert_eq!(self.policies.len(), lanes * (t.width + 1));
        for id in 0..n {
            kernel::initialize(id, lanes, n, &mut self.tree, &self.roots);
        }
        // Increasing slot numbers form a topological order. No depth barrier is needed.
        for id in 0..n {
            let level = self.level(id);
            kernel::expand(
                id,
                level,
                lanes,
                t.width,
                t.edges,
                &t.table,
                &self.roots,
                &mut self.tree,
            );
        }
        for id in (0..n).rev() {
            let level = self.level(id);
            kernel::propagate(
                id,
                level,
                lanes,
                t.width,
                t.edges,
                c,
                &t.table,
                &t.data,
                &self.tree,
                &mut self.values,
                &mut self.policies,
            );
        }
    }

    fn level(&self, id: usize) -> usize {
        let n = self.tree.len() / 5;
        (self.tree[id + 3 * n] + self.tree[id + 4 * n]) as usize - 1
    }

    pub fn output(&self, t: &Table, lane: usize) -> Output {
        let lanes = self.lanes;
        let n = self.tree.len() / 5;
        let mut counts = vec![0; t.width];
        let mut depth = 0;
        for id in (lane..n).step_by(lanes) {
            assert!(self.values[id + n] <= 1e-11 && self.values[id].is_finite());
            let level = self.level(id);
            depth = depth.max(level);
            if level == 1 {
                let a = self.tree[id + 2 * n] as usize % t.width;
                assert_eq!(counts[a], 0);
                counts[a] = self.tree[id];
            }
        }
        let policy: Vec<_> = (0..t.width)
            .map(|a| self.policies[lane + lanes * a])
            .collect();
        let mut action = 0;
        for i in 0..t.width {
            assert!(policy[i] >= 0.);
            assert_eq!(counts[i] > 0, policy[i] > 0.);
            if policy[i] > policy[action] {
                action = i;
            }
        }
        assert!((policy.iter().sum::<f64>() - 1.).abs() < 1e-12);
        assert_eq!(counts.iter().sum::<u32>() as usize + 1, n / lanes);
        Output {
            action,
            depth,
            value: self.values[lane],
            counts,
            policy,
        }
    }
}
