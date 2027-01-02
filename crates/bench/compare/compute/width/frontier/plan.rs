//! Compare a pending branch with the most promising unopened offer.

use super::world::{Model, N};
use arbolearn::{
    model::{self, Evaluator, Input, ModelSearch, Transition},
    search::{Config, Noise, RootPolicy, Spec},
};
use std::{cell::Cell, time::Instant};

const LOW: i32 = i32::MIN / 2;
#[derive(Default, Clone, Copy, Debug)]
pub struct Outcome {
    pub action: usize,
    pub read: usize,
    pub visits: usize,
    pub checked: usize,
    pub reread: usize,
    pub proof: bool,
    pub choose_ns: u128,
    pub read_ns: u128,
}

fn front(env: &Model, order: &[usize], name: &str) -> usize {
    let offers = &env.menu(0).bids;
    let first = offers[order[0]].upper;
    let value = name[1..].parse::<usize>().unwrap();
    match name.as_bytes()[0] {
        b'g' => order
            .iter()
            .take_while(|&&i| first - offers[i].upper <= value as i32 * env.limit() / 4)
            .count()
            .clamp(1, 32),
        b'm' => {
            let total: f64 = offers.iter().map(|q| f64::from(q.prior)).sum();
            let mut mass = 0.;
            for (i, &a) in order[..32].iter().enumerate() {
                mass += f64::from(offers[a].prior);
                if mass * 100. >= total * value as f64 {
                    return i + 1;
                }
            }
            32
        }
        b'f' | b'e' => value,
        _ => unreachable!(),
    }
}

#[derive(Clone, Copy)]
struct Pending {
    parent: usize,
    a: usize,
    arm: usize,
    upper: i32,
    left: i32,
}

pub fn direct(env: &mut Model, b: usize, name: &str) -> Outcome {
    let mut order = std::array::from_fn::<_, N, _>(|i| i);
    order.sort_unstable_by_key(|&i| (-env.menu(0).bids[i].upper, i));
    if name == "z" {
        return Outcome {
            action: order[0],
            read: order[0],
            ..Outcome::default()
        };
    }
    let refill = name.starts_with('r');
    let code = name.strip_prefix('r').unwrap_or(name);
    let free = matches!(code, "d" | "b" | "p" | "q");
    let k = if free { N } else { front(env, &order, code) };
    let price = match code {
        "b" => 0,
        "p" => env.loss,
        _ => 2 * env.loss / 3,
    };
    let depth = env.menu(0).left;
    let mut opened = 0;
    let mut pending = Vec::<Pending>::with_capacity(3 * b + 1);
    let mut best = (LOW, N);
    let mut checked = 0;
    loop {
        let used = env.rows();
        let mut next = (LOW, 0);
        let mut final_choice = best;
        checked += pending.len();
        for (i, e) in pending.iter().enumerate() {
            if e.upper <= best.0 {
                continue;
            }
            let score = e.upper - price * e.left;
            if score > next.0 {
                next = (score, i);
            }
            let estimate = e.upper - env.loss * e.left;
            if estimate > final_choice.0 || estimate == final_choice.0 && e.arm < final_choice.1 {
                final_choice = (estimate, e.arm);
            }
        }
        let can_open = opened < k || (refill && next.0 == LOW && opened < N);
        let mut offer = LOW;
        if can_open {
            checked += 1;
            let upper = env.menu(0).bids[order[opened]].upper;
            if upper > best.0 {
                offer = upper - price * (depth + i32::from(code == "q"));
            }
        }
        let proof = offer == LOW && next.0 == LOW;
        if proof || used == b {
            let action = if proof { best.1 } else { final_choice.1 };
            assert!(action < N);
            return Outcome {
                action,
                read: action,
                checked,
                visits: used,
                proof,
                ..Outcome::default()
            };
        }
        let open = offer > LOW
            && (next.0 == LOW
                || if free {
                    offer > next.0
                } else {
                    !code.starts_with('e') || used * k >= opened * b
                });
        let (parent, a, arm) = if open {
            let arm = order[opened];
            opened += 1;
            (0, arm, arm)
        } else {
            let e = pending.swap_remove(next.1);
            (e.parent, e.a, e.arm)
        };
        let h = env.pay(parent, a);
        let node = env.menu(h);
        if node.left == 0 {
            if node.upper > best.0 || node.upper == best.0 && arm < best.1 {
                best = (node.upper, arm);
            }
        } else {
            pending.extend(node.bids.iter().enumerate().map(|(a, bid)| Pending {
                parent: h,
                a,
                arm,
                upper: bid.upper,
                left: node.left,
            }));
        }
    }
}

// The guarded searches stop only with a complete path dominating all 128 offers.
struct Native<'a> {
    env: &'a mut Model,
    stop: &'a Cell<bool>,
    limit: usize,
    live: Vec<(usize, usize, i32, usize)>,
    best: (i32, usize),
    checked: usize,
    proof: bool,
    guard: bool,
}

impl Evaluator<usize, usize, f64> for Native<'_> {
    fn evaluate(
        &mut self,
        batch: &[&Input<usize, usize>],
        out: &mut Vec<Transition<usize, usize, f64>>,
    ) {
        assert_eq!(batch.len(), 1);
        self.env.evaluate(batch, out);
        let h = self.env.rows();
        if self.guard {
            let q = batch[0];
            let i = self
                .live
                .iter()
                .position(|e| e.0 == q.parent && e.1 == q.action)
                .unwrap();
            self.checked += i + 1;
            let arm = self.live.swap_remove(i).3;
            let node = self.env.menu(h);
            if node.left == 0 {
                if node.upper > self.best.0 || node.upper == self.best.0 && arm < self.best.1 {
                    self.best = (node.upper, arm);
                }
            } else {
                self.live.extend(
                    node.bids
                        .iter()
                        .enumerate()
                        .map(|(a, bid)| (h, a, bid.upper, arm)),
                );
            }
            if self.best.0 > LOW {
                self.proof = self.live.iter().all(|e| {
                    self.checked += 1;
                    e.2 <= self.best.0
                });
            }
        }
        self.stop.set(h >= self.limit || self.proof);
    }
}

fn reduce(
    tree: &ModelSearch<usize, usize, f64>,
    node: arbolearn::search::NodeView<usize, f64>,
    env: &Model,
    checks: &mut usize,
) -> (i32, usize) {
    let Some(&h) = tree.node_handle(node) else {
        return (0, 0);
    };
    let menu = env.menu(h);
    let mut best = (LOW, N);
    for e in node.edges() {
        *checks += 1;
        let value = if let Some(b) = e.backup() {
            b.reward as i32 + reduce(tree, e.child.unwrap(), env, checks).0
        } else if h != 0 {
            menu.bids[e.action].upper - menu.upper - menu.left * env.loss
        } else {
            continue;
        };
        if value > best.0 || (value == best.0 && e.action < best.1) {
            best = (value, e.action);
        }
    }
    best
}

pub fn native(env: &mut Model, b: usize, name: &str) -> Outcome {
    let guarded = name != "play";
    let k = if guarded {
        name[1..].parse::<u32>().unwrap()
    } else {
        16
    };
    let limit = if name.starts_with('l') { 2 * b } else { b };
    let mut tree = ModelSearch::new(&env.predict(0), Config::default()).unwrap();
    let mut spec = Spec::halving(limit as u32);
    spec.root = RootPolicy::Halving { candidates: k };
    spec.noise = Noise::Zero;
    tree.begin(spec).unwrap();
    let stop = Cell::new(false);
    let live = if guarded {
        env.menu(0)
            .bids
            .iter()
            .enumerate()
            .map(|(a, q)| (0, a, q.upper, a))
            .collect()
    } else {
        Vec::new()
    };
    let mut evaluator = Native {
        env,
        stop: &stop,
        limit: b,
        live,
        best: (LOW, N),
        checked: 0,
        proof: false,
        guard: guarded,
    };
    model::single_until(&mut tree, &mut evaluator, 1, |o| {
        stop.get() || o.visits().1 >= limit as u64
    })
    .unwrap();
    let visits = tree.outcome().visits().1 as usize;
    assert!(tree.drained() && visits <= limit && evaluator.env.rows() <= b);
    assert!(stop.get() || visits == limit);
    let start = Instant::now();
    let action = if evaluator.proof {
        evaluator.best.1
    } else {
        tree.outcome().played_action().unwrap()
    };
    let choose_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    let mut reread = 0;
    let read = if evaluator.proof {
        evaluator.best.1
    } else {
        reduce(
            &tree,
            tree.outcome().root_node(),
            evaluator.env,
            &mut reread,
        )
        .1
    };
    let read_ns = start.elapsed().as_nanos();
    assert!(reread == 0 || reread == evaluator.env.slots);
    Outcome {
        action,
        read,
        visits,
        checked: evaluator.checked,
        reread,
        proof: evaluator.proof,
        choose_ns,
        read_ns,
    }
}

#[test]
fn terminal_has_no_handle_and_no_future_value() {
    let mut env = Model::new(super::Task::Route, 2048, 7);
    let mut tree = ModelSearch::new(&env.predict(0), Config::default()).unwrap();
    let mut spec = Spec::halving(64);
    spec.root = RootPolicy::Halving { candidates: 2 };
    spec.noise = Noise::Zero;
    tree.begin(spec).unwrap();
    model::single_until(&mut tree, &mut env, 1, |o| o.visits().1 >= 64).unwrap();
    let mut pending = vec![tree.outcome().root_node()];
    let mut terminal = 0;
    while let Some(node) = pending.pop() {
        if node.edges().next().is_none() {
            terminal += 1;
            assert!(tree.node_handle(node).is_none());
            assert_eq!(reduce(&tree, node, &env, &mut 0), (0, 0));
        } else {
            assert!(env.menu(*tree.node_handle(node).unwrap()).left > 0);
            pending.extend(node.edges().filter_map(|e| e.child));
        }
    }
    assert!(terminal > 0);
    assert_eq!(terminal, env.terminals);
}
