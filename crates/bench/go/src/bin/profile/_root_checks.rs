//! Root construction with the default path check and with Go's read-only check.

use super::{Config, Game, Go, Player, Rng, Search, Step, ZeroSum, position};
use std::hint::black_box;
use std::time::Instant;

/// Same rules and board layout. Only the read-only check uses the trait default.
#[derive(Clone)]
struct Replay(Go);

impl Game for Replay {
    type Action = u16;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.0.to_move()
    }
    fn legal_actions(&self, actions: &mut Vec<u16>) {
        self.0.legal_actions(actions);
    }
    fn play(&mut self, action: u16) {
        self.0.play(action);
    }
    fn try_play(&mut self, action: u16) -> Step<ZeroSum> {
        self.0.try_play(action)
    }
    fn outcome(&self) -> Option<ZeroSum> {
        self.0.outcome()
    }
    fn key(&self) -> Option<u128> {
        self.0.key()
    }
}

#[test]
fn root_checks_agree_on_every_listed_go_move() {
    let mut rng = Rng::new(7);
    for plies in [0, 120, 250] {
        let go = position(plies, &mut rng);
        let replay = Replay(go.clone());
        let mut moves = Vec::new();
        go.legal_actions(&mut moves);
        for mv in moves {
            assert_eq!(go.check_play(mv), replay.check_play(mv));
        }
    }
}

fn time<G: Game>(state: &G) -> u128 {
    let trials = 128;
    let start = Instant::now();
    for _ in 0..trials {
        black_box(Search::new(black_box(state).clone(), Config::default()));
    }
    start.elapsed().as_nanos() / trials
}

#[test]
#[ignore = "paired measurement of root construction, run in release mode"]
fn root_check_cost() {
    let mut rng = Rng::new(7);
    for plies in [0, 120, 250] {
        let go = position(plies, &mut rng);
        let replay = Replay(go.clone());
        let mut moves = Vec::new();
        go.legal_actions(&mut moves);
        let mut full = Vec::new();
        let mut read = Vec::new();
        for trial in 0..=10 {
            let (a, b) = if trial % 2 == 0 {
                (time(&replay), time(&go))
            } else {
                let b = time(&go);
                (time(&replay), b)
            };
            if trial > 0 {
                full.push(a);
                read.push(b);
            }
        }
        full.sort_unstable();
        read.sort_unstable();
        println!(
            "{plies} plies, {} moves, ns/root: replay {full:?}, read-only {read:?}",
            moves.len()
        );
    }
}
