//! Two real root allocators over the same fixed continuation.

#[path = "../../width/defaults/method.rs"]
mod method;

use arbolearn::{
    game::Player,
    model::{self, Evaluator, Input, ModelSearch, Prediction, Transition},
    sampled::{self, Game, Session, Turn},
    utility::ZeroSum,
};
use std::cell::RefCell;

type Node = Option<usize>;
type Reply = Prediction<Node, usize, ZeroSum>;
type Sample<'a> = dyn FnMut(usize) -> i32 + 'a;

struct Chain<'a> {
    draw: &'a mut Sample<'a>,
    depths: [usize; 8],
    traversals: usize,
}

impl Evaluator<Node, usize, ZeroSum> for Chain<'_> {
    fn evaluate(
        &mut self,
        batch: &[&Input<Node, usize>],
        out: &mut Vec<Transition<Node, usize, ZeroSum>>,
    ) {
        for input in batch {
            let arm = input.parent.unwrap_or(input.action);
            self.depths[arm] += 1;
            self.traversals += self.depths[arm];
            out.push(Transition {
                reward: ZeroSum(0.),
                discount: 1.,
                child: Prediction::Decision {
                    handle: Some(arm),
                    player: 0,
                    value: ZeroSum(-(self.draw)(arm) as f64),
                    actions: vec![0],
                    priors: vec![1.],
                },
            });
        }
    }
}

#[derive(Default)]
pub struct ResultRow {
    pub action: usize,
    pub estimates: [(usize, f64); 8],
    pub nodes: usize,
    pub traversals: usize,
}

pub fn halving(budget: u32, key: u64, draw: &mut Sample<'_>) -> ResultRow {
    let (config, spec) = method::plan("T16", budget, key);
    let root: Reply = Prediction::Decision {
        handle: None,
        player: 0,
        value: ZeroSum(0.),
        actions: (0..8).collect(),
        priors: vec![1.; 8],
    };
    let mut chain = Chain {
        draw,
        depths: [0; 8],
        traversals: 0,
    };
    let mut tree = ModelSearch::new(&root, config).unwrap();
    tree.begin(spec).unwrap();
    model::single(&mut tree, &mut chain, 1, || false).unwrap();
    let res = tree.outcome();
    let mut row = ResultRow {
        action: res.played_action().unwrap(),
        nodes: res.node_count(),
        traversals: chain.traversals,
        ..Default::default()
    };
    for a in res.actions() {
        row.estimates[a.action] = (a.visits as usize, -a.value.unwrap().0);
    }
    assert_eq!(row.nodes, 1 + budget as usize);
    row
}

struct Dispatch<'a> {
    draw: &'a dyn Fn(usize) -> i32,
    value: Option<ZeroSum>,
}

impl Game for Dispatch<'_> {
    type Key = ();
    type Action = usize;
    type Utility = ZeroSum;

    fn turn(&self) -> Turn<ZeroSum> {
        self.value.map_or(Turn::Decision(0), Turn::Terminal)
    }
    fn information(&self, _: Player) {}
    fn action_count(&self, _: Player) -> usize {
        8
    }
    fn action(&self, _: Player, i: usize) -> usize {
        i
    }
    fn play(&mut self, actions: &[usize]) {
        self.value = Some(ZeroSum(-(self.draw)(actions[0]) as f64));
    }
}

pub fn uct(budget: u32, key: u64, exploration: f64, draw: &mut Sample<'_>) -> ResultRow {
    let options = sampled::Config {
        seed: key,
        simulations: budget,
        exploration,
        max_depth: 2,
        ..Default::default()
    };
    let draws = RefCell::new(draw);
    let sample = |i| (draws.borrow_mut())(i);
    let mut tree = Session::new_portable(0, options).unwrap();
    let n = tree
        .rollouts(budget, |_| Dispatch {
            draw: &sample,
            value: None,
        })
        .unwrap();
    assert_eq!(n, budget);
    let res = tree.outcome().unwrap();
    let mut row = ResultRow {
        action: res.best().unwrap(),
        nodes: res.information_sets,
        traversals: n as usize,
        ..Default::default()
    };
    for a in res.policy {
        row.estimates[a.action] = (a.visits as usize, -a.mean);
    }
    row
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_track_empirical_cost() {
        for budget in [64, 256] {
            for rule in [0., 8., 32., 128., 512.] {
                let mut totals = [0; 8];
                let mut visits = [0; 8];
                let mut draw = |i: usize| {
                    visits[i] += 1;
                    let cost = 73 * i as i32 + visits[i] % 3;
                    totals[i] += cost;
                    cost
                };
                let result = if rule == 0. {
                    halving(budget, 11, &mut draw)
                } else {
                    uct(budget, 11, rule, &mut draw)
                };
                assert_eq!(result.action, 0);
                assert_eq!(visits.iter().sum::<i32>(), budget as i32);
                for (i, (n, c)) in result.estimates.iter().enumerate() {
                    assert_eq!(*n, visits[i] as usize);
                    assert!((c * *n as f64 - totals[i] as f64).abs() < 1e-8);
                }
            }
        }
    }
}
