//! One-pile normal-play Nim. Action i removes i + 1 stones, as in OpenSpiel.
//! Every engine uses one uniform random playout at each new node where play continues.

use arbolearn::driver::{self, Evaluated, Evaluator};
use arbolearn::game::{Game, Player, ZeroSum};
use arbolearn::rng::Rng;
use arbolearn::sampled::{self, Turn, Width};
use arbolearn::search::{Config, Interior, RootPolicy, Search, Spec};
use mctrust::{Environment, Outcome, Reward, SearchConfig, TreeSearch};
use serde_json::json;
use std::cell::Cell;
use std::time::Instant;

thread_local! {
    static GENERATED: Cell<u64> = const { Cell::new(0) };
}

#[derive(Clone, Copy)]
struct Pile {
    left: u32,
    player: Player,
}

impl Pile {
    fn take(&mut self, action: u32) {
        assert!(action < self.left);
        self.left -= action + 1;
        self.player ^= 1;
    }

    fn result(&self) -> Option<ZeroSum> {
        (self.left == 0).then_some(ZeroSum(if self.player == 0 { -1.0 } else { 1.0 }))
    }

    // The graph expands from the front and `mctrust` from the back. Start both near half the pile so neither order reaches only tiny successors.
    fn moves(&self) -> impl Iterator<Item = u32> {
        let mid = self.left / 2;
        (mid..self.left).chain(0..mid)
    }

    fn list(&self) -> Vec<u32> {
        GENERATED.set(GENERATED.get() + u64::from(self.left));
        self.moves().collect()
    }
}

impl sampled::Game for Pile {
    type Action = u32;
    type Key = u32;
    type Utility = ZeroSum;

    fn turn(&self) -> Turn<ZeroSum> {
        self.result()
            .map_or(Turn::Decision(self.player), Turn::Terminal)
    }
    fn information(&self, _: Player) -> u32 {
        self.left
    }
    fn action_count(&self, _: Player) -> usize {
        self.left as usize
    }
    fn action(&self, _: Player, i: usize) -> u32 {
        GENERATED.set(GENERATED.get() + 1);
        ((i as u64 + u64::from(self.left / 2)) % u64::from(self.left)) as u32
    }
    fn play(&mut self, actions: &[u32]) {
        self.take(actions[0]);
    }
}

impl Game for Pile {
    type Action = u32;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.player
    }
    fn legal_actions(&self, out: &mut Vec<u32>) {
        GENERATED.set(GENERATED.get() + u64::from(self.left));
        out.extend(self.moves());
    }
    fn play(&mut self, action: u32) {
        self.take(action);
    }
    fn outcome(&self) -> Option<ZeroSum> {
        self.result()
    }
}

struct Leaves(Rng);

impl Evaluator<Pile> for Leaves {
    fn evaluate(&mut self, batch: &[&Pile], out: &mut Vec<Evaluated<u32, ZeroSum>>) {
        for &&root in batch {
            let mut game = root;
            while game.left != 0 {
                GENERATED.set(GENERATED.get() + 1);
                game.take((self.0.next_u64() % u64::from(game.left)) as u32);
            }
            out.push(Evaluated {
                value: game.result().unwrap(),
                actions: root.list(),
                priors: vec![1.0; root.left as usize],
            });
        }
    }
}

impl Environment for Pile {
    type Action = u32;
    fn legal_actions(&self) -> Vec<u32> {
        self.list()
    }
    fn apply(&mut self, action: &u32) {
        self.take(*action);
    }
    fn evaluate(&self) -> Outcome {
        if self.left == 0 {
            Outcome::Terminal(Reward::new(-1.0))
        } else {
            Outcome::Ongoing
        }
    }
    fn current_player(&self) -> usize {
        self.player as usize
    }
    fn num_players(&self) -> usize {
        2
    }
}

fn peak() -> u64 {
    let data = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = data.lines().find(|s| s.starts_with("VmHWM:")).unwrap();
    line.split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u64>()
        .unwrap()
        * 1024
}

pub(super) fn measure(mut config: sampled::Config, library: &str, left: u32) {
    let root = Pile { left, player: 0 };
    let before = peak();
    let start = Instant::now();
    let (action, nodes, edges) = match library {
        "sampled" | "widen" => {
            if library == "widen" {
                config.width = Width::Progressive;
            }
            let out = sampled::rollouts(0, config, |_| root).unwrap();
            (
                out.best_known(&root, 1.0).unwrap(),
                out.information_sets,
                Some(out.edges),
            )
        }
        "graph" => {
            let mut search = Search::new(
                root,
                Config {
                    interior: Interior::Uct {
                        c: config.exploration,
                    },
                    seed: config.seed,
                    ..Config::default()
                },
            );
            search
                .begin(Spec {
                    root: RootPolicy::Interior,
                    ..Spec::halving(config.simulations)
                })
                .unwrap();
            driver::single(&mut search, &mut Leaves(Rng::new(config.seed)), 1, || false).unwrap();
            let out = search.outcome();
            (out.played_action().unwrap(), out.node_count(), None)
        }
        "mctrust" => {
            let settings = SearchConfig::builder()
                .iterations(config.simulations as usize)
                .build();
            let mut search = TreeSearch::with_seed(root, settings, config.seed);
            (search.run().unwrap(), search.tree_size(), None)
        }
        _ => panic!("unknown library"),
    };
    let seconds = start.elapsed().as_secs_f64();
    let growth = peak().saturating_sub(before);
    assert!(action < left);
    println!(
        "{}",
        json!({
            "seconds":seconds,"nodes":nodes,"edges":edges,"generated": GENERATED.get(),
            "rss":growth,"optimal":action+1==left
        })
    );
}

#[test]
fn only_a_known_terminal_beats_the_visit_tie() {
    let root = Pile {
        left: 64,
        player: 0,
    };
    let config = sampled::Config {
        simulations: 64,
        ..sampled::Config::default()
    };
    let out = sampled::rollouts(0, config, |_| root).unwrap();
    assert_eq!(out.best_known(&root, 1.0), Some(63));
    assert!(out.policy.iter().all(|m| m.visits == 1));
}
