//! Short comparisons driven by `python/sampled_bench.py`. Each JSON record describes one search. The Python harness supplies the exact game oracles.

use arbolearn::game::{Player, ZeroSum};
use arbolearn::sampled::{self, Config, Game, Turn};
use serde_json::json;
use std::time::Instant;

#[path = "sampled/nim.rs"]
mod nim;

/// A Kuhn poker history encoded by appending one bit per action after a leading one.
#[derive(Clone, Copy)]
struct Kuhn {
    cards: [u8; 2],
    history: u8,
}

impl Game for Kuhn {
    type Action = u8;
    type Key = (u8, u8);
    type Utility = ZeroSum;

    fn turn(&self) -> Turn<ZeroSum> {
        let showdown = if self.cards[0] > self.cards[1] {
            1.0
        } else {
            -1.0
        };
        match self.history {
            1 | 5 => Turn::Decision(0),
            2 | 3 => Turn::Decision(1),
            4 => Turn::Terminal(ZeroSum(showdown)), // check, check.
            6 => Turn::Terminal(ZeroSum(1.0)),      // bet, fold.
            10 => Turn::Terminal(ZeroSum(-1.0)),    // check, bet, fold.
            7 | 11 => Turn::Terminal(ZeroSum(2.0 * showdown)),
            _ => unreachable!(),
        }
    }

    fn information(&self, p: Player) -> Self::Key {
        (self.cards[p as usize], self.history)
    }
    fn action_count(&self, _: Player) -> usize {
        2
    }
    fn action(&self, _: Player, i: usize) -> u8 {
        i as u8
    }
    fn play(&mut self, actions: &[u8]) {
        self.history = 2 * self.history + actions[0];
    }
}

fn kuhn(config: Config) {
    for (history, suffix, p) in [(1, "", 0), (2, "p", 1), (3, "b", 1), (5, "pb", 0)] {
        for card in 0..3 {
            let start = Instant::now();
            let out = sampled::rollouts(p, config, |rng| {
                let other = (card + 1 + (rng.next_u64() & 1) as u8) % 3;
                let cards = if p == 0 { [card, other] } else { [other, card] };
                Kuhn { cards, history }
            })
            .unwrap();
            let seconds = start.elapsed().as_secs_f64();
            let policy: Vec<_> = out
                .policy
                .iter()
                .map(|m| (m.action, m.probability))
                .collect();
            println!(
                "{}",
                json!({"key":format!("{card}{suffix}"),"seconds":seconds,"policy":policy})
            );
        }
    }
}

struct Matrix {
    payoff: [[f64; 3]; 3],
    result: Option<ZeroSum>,
}

impl Game for Matrix {
    type Action = usize;
    type Key = ();
    type Utility = ZeroSum;

    fn turn(&self) -> Turn<ZeroSum> {
        self.result.map_or(Turn::Simultaneous, Turn::Terminal)
    }
    fn information(&self, _: Player) {}
    fn action_count(&self, _: Player) -> usize {
        3
    }
    fn action(&self, _: Player, i: usize) -> usize {
        i
    }
    fn play(&mut self, actions: &[usize]) {
        self.result = Some(ZeroSum(self.payoff[actions[0]][actions[1]]));
    }
}

fn matrix(config: Config, data: &str) {
    let payoff: [[f64; 3]; 3] = serde_json::from_str(data).unwrap();
    for p in 0..2 {
        let out = sampled::rollouts(p, config, |_| Matrix {
            payoff,
            result: None,
        })
        .unwrap();
        let mut policy = [0.0; 3];
        for m in out.policy {
            policy[m.action] = m.probability;
        }
        println!("{}", json!({"player":p,"policy":policy}));
    }
}

// OpenSpiel supplies the entire small public game for the best-response oracle.
// A key is a public history, so this adapter must not be used with private bids.
#[derive(serde::Deserialize)]
struct Node {
    value: Option<f64>,
    children: Vec<Vec<usize>>,
}

struct Public<'a> {
    nodes: &'a [Node],
    id: usize,
}

impl Game for Public<'_> {
    type Action = usize;
    type Key = usize;
    type Utility = ZeroSum;

    fn turn(&self) -> Turn<ZeroSum> {
        self.nodes[self.id]
            .value
            .map_or(Turn::Simultaneous, |v| Turn::Terminal(ZeroSum(v)))
    }
    fn information(&self, _: Player) -> usize {
        self.id
    }
    fn action_count(&self, p: Player) -> usize {
        let table = &self.nodes[self.id].children;
        if p == 0 { table.len() } else { table[0].len() }
    }
    fn action(&self, _: Player, i: usize) -> usize {
        i
    }
    fn play(&mut self, actions: &[usize]) {
        self.id = self.nodes[self.id].children[actions[0]][actions[1]];
    }
}

fn public_tree(config: Config, data: &str) {
    let nodes: Vec<Node> = serde_json::from_str(data).unwrap();
    let mut seeds = arbolearn::rng::Rng::new(config.seed);
    for (id, node) in nodes.iter().enumerate().filter(|(_, n)| n.value.is_none()) {
        let mut policies = Vec::new();
        for p in 0..2 {
            let settings = Config {
                seed: seeds.next_u64(),
                ..config
            };
            let out = sampled::rollouts(p, settings, |_| Public { nodes: &nodes, id }).unwrap();
            let mut policy = vec![
                0.0;
                if p == 0 {
                    node.children.len()
                } else {
                    node.children[0].len()
                }
            ];
            for m in out.policy {
                policy[m.action] = m.probability;
            }
            policies.push(policy);
        }
        println!("{}", json!({"id":id,"policy":policies}));
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let config = Config {
        simulations: args[1].parse().unwrap(),
        seed: args[2].parse().unwrap(),
        exploration: 2.0,
        ..Config::default()
    };
    match args[0].as_str() {
        "kuhn" => kuhn(config),
        "matrix" => matrix(config, &args[3]),
        "public" => public_tree(config, &args[3]),
        "nim" => nim::measure(config, &args[3], args[4].parse().unwrap()),
        _ => panic!(
            "usage: sampled kuhn|matrix|public|nim simulations seed [payoff|tree|library pile]"
        ),
    }
}

#[test]
fn all_kuhn_deals_conserve_chips() {
    for a in 0..3 {
        for b in 0..3 {
            if a == b {
                continue;
            }
            for (line, expected) in [
                (&[0, 0][..], if a > b { 1.0 } else { -1.0 }),
                (&[1, 0], 1.0),
                (&[0, 1, 0], -1.0),
                (&[1, 1], if a > b { 2.0 } else { -2.0 }),
                (&[0, 1, 1], if a > b { 2.0 } else { -2.0 }),
            ] {
                let mut state = Kuhn {
                    cards: [a, b],
                    history: 1,
                };
                for (i, &action) in line.iter().enumerate() {
                    assert_eq!(state.turn(), Turn::Decision((i % 2) as Player));
                    state.play(&[action]);
                }
                assert_eq!(state.turn(), Turn::Terminal(ZeroSum(expected)));
            }
        }
    }
}
