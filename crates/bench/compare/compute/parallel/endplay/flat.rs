//! Flat Monte Carlo and direct controls for the same neural evaluator.

use crate::{
    board::{Move, Othello},
    interface::{Decision, Leaf, Predict, terminal, value},
};
use arbolearn::rng::Rng;

fn direct(root: &Leaf) -> Decision {
    let mut action = root.legal[0].0;
    let mut policy = [0.; 65];
    let mass: f64 = root.legal.iter().map(|&(_, p)| f64::from(p)).sum();
    for &(a, p) in &root.legal {
        policy[a as usize] = f64::from(p) / mass;
        if policy[a as usize] > policy[action as usize] {
            action = a;
        }
    }
    Decision {
        action,
        value: root.value,
        policy,
        counts: [0; 65],
        transitions: 0,
        depth: 0,
    }
}

struct Path {
    root: usize,
    ticket: usize,
    depth: u32,
    rng: Rng,
}

struct Trial {
    order: Vec<Move>,
    returns: Vec<f64>,
    next: usize,
    rng: Rng,
    depth: u32,
    transitions: u32,
}

impl Trial {
    fn start(root: &Leaf, seed: u64, horizon: u32, budget: usize) -> Self {
        let mut actions = root.legal.clone();
        actions.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let tickets = if horizon == 1 {
            actions.len()
        } else {
            budget / horizon as usize
        };
        assert!(tickets > 0);
        Self {
            order: actions.iter().map(|&(a, _)| a).collect(),
            returns: vec![0.; tickets],
            next: 0,
            rng: Rng::new(seed),
            depth: 0,
            transitions: 0,
        }
    }

    fn launch(&mut self, root: usize, input: &Leaf, batch: &mut Vec<Othello>) -> Path {
        let ticket = self.next;
        self.next += 1;
        batch.push(input.play(self.order[ticket % self.order.len()]));
        Path {
            root,
            ticket,
            depth: 1,
            rng: self.rng.fork(),
        }
    }

    fn finish(self, root: &Leaf) -> Decision {
        // Fold in ticket order even if short games finished before earlier paths.
        let mut counts = [0; 65];
        let mut sums = [0.; 65];
        for (&a, score) in self.order.iter().cycle().zip(self.returns) {
            counts[a as usize] += 1;
            sums[a as usize] += score;
        }
        let mean = |a: Move| sums[a as usize] / f64::from(counts[a as usize]);
        let mut action = self.order[0];
        let mut value = mean(action);
        for &a in &self.order[1..] {
            if counts[a as usize] == 0 {
                break;
            }
            let q = mean(a);
            let better = if root.board.to_move == 0 {
                q > value
            } else {
                q < value
            };
            if better {
                (action, value) = (a, q);
            }
        }
        let mut policy = [0.; 65];
        policy[action as usize] = 1.;
        Decision {
            action,
            value,
            policy,
            counts,
            transitions: self.transitions,
            depth: self.depth,
        }
    }
}

/// Roots are live predictions. The flat horizon includes the first move and each pass.
/// A ticket buys one path. Its unused steps at a terminal never buy another path.
pub fn decide<P: Predict>(
    provider: &mut P,
    roots: &[Leaf],
    seeds: &[u64],
    name: &str,
    budget: usize,
    cap: usize,
) -> Vec<Decision> {
    assert_eq!(roots.len(), seeds.len());
    assert!(
        roots
            .iter()
            .all(|r| !r.legal.is_empty() && !terminal(r.board))
    );
    let horizon = match name {
        "Z" => return roots.iter().map(direct).collect(),
        "A" => 1,
        "F4" => 4,
        "F8" => 8,
        _ => panic!("unknown flat rule"),
    };
    assert!(cap > 0);
    let mut trials: Vec<_> = roots
        .iter()
        .zip(seeds)
        .map(|(r, &seed)| Trial::start(r, seed, horizon, budget))
        .collect();
    let mut paths = Vec::new();
    let mut boards = Vec::new();
    for (i, trial) in trials.iter_mut().enumerate() {
        for _ in 0..cap.min(trial.returns.len()) {
            paths.push(trial.launch(i, &roots[i], &mut boards));
        }
    }
    while !paths.is_empty() {
        let mut leaves = provider.batch(&boards).into_iter();
        assert_eq!(leaves.len(), paths.len());
        for (leaf, &board) in leaves.as_slice().iter().zip(&boards) {
            assert_eq!(leaf.board, board);
            assert_eq!(leaf.legal.is_empty(), terminal(board));
            if leaf.legal.is_empty() {
                assert_eq!(leaf.value, value(board));
            }
        }
        boards.clear();
        // Each live path owns one request slot. Refill it only for its own root.
        paths.retain_mut(|path| {
            let leaf = leaves.next().unwrap();
            let i = path.root;
            let trial = &mut trials[i];
            trial.transitions += 1;
            trial.depth = trial.depth.max(path.depth);
            if path.depth == horizon || leaf.legal.is_empty() {
                trial.returns[path.ticket] = leaf.value;
                if trial.next == trial.returns.len() {
                    return false;
                }
                *path = trial.launch(i, &roots[i], &mut boards);
            } else {
                let k = path
                    .rng
                    .weighted_index(leaf.legal.iter().map(|&(_, p)| f64::from(p)))
                    .unwrap();
                boards.push(leaf.play(leaf.legal[k].0));
                path.depth += 1;
            }
            true
        });
    }
    trials
        .into_iter()
        .zip(roots)
        .map(|(t, r)| t.finish(r))
        .collect()
}

#[cfg(test)]
#[path = "flat_test.rs"]
mod tests;
