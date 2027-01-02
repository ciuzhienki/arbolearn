//! Single decision with terminal children. Count generated actions and peak live Rust heap requests without using process RSS or timing instrumentation.
//! usage: cargo run --release --manifest-path crates/bench/compare/Cargo.toml --example wide

use arbolearn::driver;
use arbolearn::game::{Game, ZeroSum};
use arbolearn::sampled::{self, Turn, Width};
use arbolearn::search::{Config, Interior, RootPolicy, Search, Spec};
use mctrust::{Environment, Outcome, Reward, SearchConfig, TreeSearch};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use zxqfl_mcts::tree_policy::UCTPolicy;
use zxqfl_mcts::{GameState, MCTS, MCTSManager, MoveList, SearchHandle};

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static GENERATED: AtomicUsize = AtomicUsize::new(0);

struct Counted;

// SAFETY: every request is forwarded unmodified to System. The counters use no heap storage and wrap on overflow, so the allocator cannot unwind.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let old = LIVE.fetch_add(layout.size(), Relaxed);
            PEAK.fetch_max(old.wrapping_add(layout.size()), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, layout, size) };
        if !q.is_null() {
            let growth = size.wrapping_sub(layout.size());
            let old = LIVE.fetch_add(growth, Relaxed);
            PEAK.fetch_max(old.wrapping_add(growth), Relaxed);
        }
        q
    }
}

#[global_allocator]
static ALLOC: Counted = Counted;

#[derive(Clone, Copy)]
struct Root(u32);

impl Root {
    fn list(self) -> Vec<u32> {
        GENERATED.fetch_add(self.0 as usize, Relaxed);
        (0..self.0).collect()
    }
    fn take(&mut self, a: u32) {
        assert!(a < self.0);
        self.0 = 0;
    }
}

impl sampled::Game for Root {
    type Action = u32;
    type Key = ();
    type Utility = ZeroSum;
    fn turn(&self) -> Turn<ZeroSum> {
        if self.0 == 0 {
            Turn::Terminal(ZeroSum(0.0))
        } else {
            Turn::Decision(0)
        }
    }
    fn information(&self, _: u8) {}
    fn action_count(&self, _: u8) -> usize {
        self.0 as usize
    }
    fn action(&self, _: u8, i: usize) -> u32 {
        GENERATED.fetch_add(1, Relaxed);
        i as u32
    }
    fn play(&mut self, actions: &[u32]) {
        self.take(actions[0]);
    }
}

impl Game for Root {
    type Action = u32;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<u32>) {
        GENERATED.fetch_add(self.0 as usize, Relaxed);
        out.extend(0..self.0);
    }
    fn play(&mut self, a: u32) {
        self.take(a);
    }
    fn outcome(&self) -> Option<ZeroSum> {
        (self.0 == 0).then_some(ZeroSum(0.0))
    }
}

struct Zero;

impl Environment for Root {
    type Action = u32;
    fn legal_actions(&self) -> Vec<u32> {
        self.list()
    }
    fn apply(&mut self, action: &u32) {
        self.take(*action);
    }
    fn evaluate(&self) -> Outcome {
        if self.0 == 0 {
            Outcome::Terminal(Reward::new(0.0))
        } else {
            Outcome::Ongoing
        }
    }
    fn current_player(&self) -> usize {
        usize::from(self.0 == 0)
    }
    fn num_players(&self) -> usize {
        2
    }
}

impl GameState for Root {
    type Move = u32;
    type Player = u8;
    type MoveList = Vec<u32>;
    fn current_player(&self) -> u8 {
        u8::from(self.0 == 0)
    }
    fn available_moves(&self) -> Vec<u32> {
        self.list()
    }
    fn make_move(&mut self, a: &u32) {
        self.take(*a);
    }
}

#[derive(Default)]
struct Zx;

impl MCTS for Zx {
    type State = Root;
    type Eval = Zero;
    type TreePolicy = UCTPolicy;
    type NodeData = ();
    type TranspositionTable = ();
    type ExtraThreadData = ();
}

impl zxqfl_mcts::Evaluator<Zx> for Zero {
    type StateEvaluation = i64;
    fn evaluate_new_state(
        &self,
        _: &Root,
        moves: &MoveList<Zx>,
        _: Option<SearchHandle<Zx>>,
    ) -> (Vec<()>, i64) {
        (vec![(); moves.len()], 0)
    }
    fn evaluate_existing_state(&self, _: &Root, _: &i64, _: SearchHandle<Zx>) -> i64 {
        0
    }
    fn interpret_evaluation_for_player(&self, _: &i64, _: &u8) -> i64 {
        0
    }
}

fn play(root: Root, budget: u32, engine: &str) {
    match engine {
        "graph" => {
            let mut search = Search::new(
                root,
                Config {
                    interior: Interior::Uct { c: 1.0 },
                    ..Config::default()
                },
            );
            search
                .begin(Spec {
                    root: RootPolicy::Interior,
                    ..Spec::halving(budget)
                })
                .unwrap();
            driver::single(&mut search, &mut driver::Uniform, 1, || false).unwrap();
            assert_eq!(search.outcome().visits().1, u64::from(budget));
            assert!(search.outcome().played_action().is_some());
        }
        "zxqfl" => {
            let mut search = MCTSManager::new(root, Zx, Zero, UCTPolicy::new(1.0), ());
            search.playout_n(u64::from(budget));
            let node = search.tree().root_node();
            assert_eq!(node.moves().count(), root.0 as usize);
            assert_eq!(
                node.moves().map(|m| m.visits()).sum::<u64>(),
                u64::from(budget)
            );
            assert!(search.best_move().is_some());
        }
        "mctrust" => {
            let config = SearchConfig::builder().iterations(budget as usize).build();
            let mut search = TreeSearch::with_seed(root, config, 1);
            assert!(search.run().is_some());
            assert_eq!(search.tree_size(), 1 + budget as usize);
        }
        "sampled" | "widen" => {
            let width = if engine == "widen" {
                Width::Progressive
            } else {
                Width::All
            };
            let config = sampled::Config {
                simulations: budget,
                width,
                seed: 1,
                ..sampled::Config::default()
            };
            let result = sampled::rollouts(0, config, |_| root).unwrap();
            assert_eq!(result.information_sets, 1);
            assert_eq!(result.policy.iter().map(|a| a.visits).sum::<u32>(), budget);
            assert_eq!(result.edges, GENERATED.load(Relaxed));
        }
        _ => unreachable!(),
    }
}

fn main() {
    println!("engine width visits generated peak_bytes");
    for engine in ["sampled", "widen", "graph", "mctrust", "zxqfl"] {
        for n in [64, 4096, 65536] {
            for k in [4, 64] {
                GENERATED.store(0, Relaxed);
                play(Root(n), k, engine);
                GENERATED.store(0, Relaxed);
                let start = LIVE.load(Relaxed);
                PEAK.store(start, Relaxed);
                play(Root(n), k, engine);
                let bytes = PEAK.load(Relaxed) - start;
                let calls = GENERATED.load(Relaxed);
                println!("{engine} {n} {k} {calls} {bytes}");
            }
        }
    }
}
