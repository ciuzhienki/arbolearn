//! One live visit per root. Only predictions across roots share a batch.

#[path = "../../width/defaults/method.rs"]
mod method;

use crate::{
    board::{Move, Othello},
    interface::{Decision, Leaf, Predict, terminal, value},
};
use arbolearn::{
    game::ZeroSum,
    model::{self, Evaluator, Input, ModelSearch, Prediction, Transition},
    redraw::{self, Method},
};

#[derive(Clone, Copy)]
struct Handle {
    root: usize,
    row: usize,
    depth: u32,
}

#[derive(Default)]
struct Work {
    transitions: u32,
    depth: u32,
}

struct Batch<'a, P> {
    provider: &'a mut P,
    leaves: Vec<Leaf>,
    boards: Vec<Othello>,
    work: Vec<Work>,
}

impl<P> Batch<'_, P> {
    fn prediction(
        &mut self,
        root: usize,
        depth: u32,
        leaf: Leaf,
    ) -> Prediction<Handle, Move, ZeroSum> {
        if terminal(leaf.board) {
            assert!(leaf.legal.is_empty());
            assert_eq!(leaf.value, value(leaf.board));
            return Prediction::Terminal(ZeroSum(leaf.value));
        }
        let (actions, priors) = leaf.legal.iter().copied().unzip();
        let handle = Handle {
            root,
            depth,
            row: self.leaves.len(),
        };
        let player = leaf.board.to_move;
        let value = ZeroSum(leaf.value);
        self.leaves.push(leaf);
        Prediction::Decision {
            handle,
            player,
            value,
            actions,
            priors,
        }
    }
}

impl<P: Predict> Evaluator<Handle, Move, ZeroSum> for Batch<'_, P> {
    fn evaluate(
        &mut self,
        batch: &[&Input<Handle, Move>],
        out: &mut Vec<Transition<Handle, Move, ZeroSum>>,
    ) {
        assert!(!batch.is_empty());
        assert!(
            batch
                .windows(2)
                .all(|w| w[0].parent.root < w[1].parent.root)
        );
        self.boards.clear();
        for input in batch {
            let parent = input.parent;
            self.boards.push(self.leaves[parent.row].play(input.action));
            let work = &mut self.work[parent.root];
            work.transitions += 1;
            work.depth = work.depth.max(parent.depth + 1);
        }
        let replies = self.provider.batch(&self.boards);
        assert_eq!(replies.len(), batch.len());
        for (i, (input, leaf)) in batch.iter().zip(replies).enumerate() {
            assert_eq!(leaf.board, self.boards[i], "prediction order changed");
            let parent = input.parent;
            out.push(Transition {
                reward: ZeroSum(0.),
                discount: 1.,
                child: self.prediction(parent.root, parent.depth + 1, leaf),
            });
        }
    }
}

fn read(tree: ModelSearch<Handle, Move, ZeroSum>, work: Work) -> Decision {
    assert!(tree.drained());
    let out = tree.outcome();
    let mut policy = [0.; 65];
    for (action, weight) in out.improved_policy() {
        policy[usize::from(action)] = weight;
    }
    let mut counts = [0; 65];
    for (action, count, _) in out.visit_counts() {
        counts[usize::from(action)] = count.try_into().unwrap();
    }
    Decision {
        action: out.played_action().unwrap(),
        value: out.value().0,
        policy,
        counts,
        transitions: work.transitions,
        depth: work.depth,
    }
}

pub fn decide<P: Predict>(
    provider: &mut P,
    roots: &[Leaf],
    seeds: &[u64],
    name: &str,
    budget: usize,
) -> Vec<Decision> {
    assert_eq!(roots.len(), seeds.len());
    let budget = u32::try_from(budget).unwrap();
    assert!(budget > 0);
    let (rule, alias) = match name {
        "M16" => (Method::Greedy, "T16"),
        "M4" => (Method::Greedy, "T4"),
        "W16" => (Method::Redraw, "T16"),
        "T16" | "T4" | "V16" | "V4" | "U16" | "U4" | "P16" | "P4" | "Q16" | "Q4" | "R16" | "R4" => {
            (Method::Mean, name)
        }
        _ => panic!("unknown tree rule"),
    };
    let mut batch = Batch {
        provider,
        leaves: Vec::with_capacity(roots.len()),
        boards: Vec::with_capacity(roots.len()),
        work: Vec::with_capacity(roots.len()),
    };
    // The instrumented search saves the rule at construction.
    redraw::select(rule);
    let mut trees = Vec::with_capacity(roots.len());
    for (i, (root, &seed)) in roots.iter().zip(seeds).enumerate() {
        assert!(!terminal(root.board));
        let (config, spec) = method::plan(alias, budget, seed);
        let mut tree = ModelSearch::new(&batch.prediction(i, 0, root.clone()), config).unwrap();
        tree.begin(spec).unwrap();
        trees.push(tree);
        batch.work.push(Work::default());
    }
    redraw::select(Method::Mean);
    model::lockstep(&mut trees, &mut batch, 1, || false).unwrap();
    trees
        .into_iter()
        .zip(batch.work)
        .map(|(t, w)| read(t, w))
        .collect()
}

#[cfg(test)]
#[path = "tree_test.rs"]
mod tests;
