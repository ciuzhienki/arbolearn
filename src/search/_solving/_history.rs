//! Proofs under history-dependent legality and repetition.

use super::*;

#[test]
fn history_trees_keep_proofs_on_their_own_paths() {
    use crate::_testing::shuttle::{LEFT, RIGHT, action_values, solve};
    use crate::game::HistoryTree;

    let mut checked = 0;
    for rule in [Repetition::Illegal, Repetition::Draw] {
        for interior in [
            Interior::Tracking,
            Interior::Regularized,
            Interior::Uct { c: 2. },
        ] {
            for k in [1, 7] {
                let root = HistoryTree::new(Shuttle::new(rule), (ZeroSum(-1.), ZeroSum(1.)));
                let mut search = Search::new(
                    root,
                    Config {
                        interior,
                        ..Config::default()
                    },
                );
                for ply in 0..2 {
                    let state = search.root_state().state().clone();
                    let exact = solve(&state);
                    search
                        .begin(spec(Some(8192), RootPolicy::Interior))
                        .unwrap();
                    run(&mut search, k, &mut Uniform);
                    assert!(search.store.bounded());
                    assert_sound(&search, &mut |node| {
                        checked += 1;
                        node.outcome().map_or_else(|| solve(node.state()), |u| u.0)
                    });
                    let out = search.outcome();
                    let (lo, hi) = out.bounds_for(0).unwrap();
                    assert!(lo <= exact && exact <= hi);
                    if out.stop_reason() == Some(StopReason::Solved) {
                        let a = out.played_action().unwrap();
                        assert!(action_values(&state).contains(&(a, Some(exact))));
                    }
                    if ply == 0 {
                        search.advance(RIGHT).unwrap();
                    } else if rule == Repetition::Illegal {
                        assert_eq!(search.advance(LEFT), Err(Error::UnknownAction));
                    } else {
                        search.advance(LEFT).unwrap();
                        assert_eq!(search.root_state().outcome(), Some(ZeroSum(0.)));
                    }
                }
            }
        }
    }
    println!("history bounds checked={checked}");
    assert!(checked > 100);
}

#[test]
fn history_tree_separates_equal_boards_at_the_third_occurrence() {
    use crate::_testing::shuttle::{LEFT, RIGHT};
    use crate::game::HistoryTree;
    let mut root = HistoryTree::new(
        Shuttle::new(Repetition::Threefold),
        (ZeroSum(-1.), ZeroSum(1.)),
    );
    let initial = root.state().key();
    for repeated in [false, true] {
        root.play(RIGHT);
        root.play(LEFT);
        assert!(root.key().is_none());
        assert_eq!(root.outcome(), repeated.then_some(ZeroSum(0.)));
        if !repeated {
            assert_eq!(root.state().key(), initial);
        }
    }
}

#[test]
fn history_tree_filters_chance_before_proving_discounted_returns() {
    use crate::game::HistoryTree;

    #[derive(Clone)]
    struct Lottery(bool);

    impl Game for Lottery {
        type Action = u8;
        type Utility = ZeroSum;
        const REWARDS: bool = true;

        fn to_move(&self) -> Player {
            0
        }
        fn legal_actions(&self, out: &mut Vec<u8>) {
            if !self.0 {
                out.extend([0, 1, 2]);
            }
        }
        fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
            if !self.0 {
                out.extend([(0, 12.), (1, 1.), (2, 3.)]);
            }
            !self.0
        }
        fn try_play(&mut self, action: u8) -> Step<ZeroSum> {
            match action {
                0 => Step::Illegal,
                1 => Step::Terminal(ZeroSum(1.)),
                _ => {
                    self.play(action);
                    Step::Legal
                }
            }
        }
        fn play(&mut self, _: u8) {
            self.0 = true;
        }
        fn outcome(&self) -> Option<ZeroSum> {
            self.0.then_some(ZeroSum(-0.5))
        }
        fn reward(&self, action: u8) -> (ZeroSum, f64) {
            (ZeroSum(if action == 1 { -0.25 } else { 0. }), 0.5)
        }
    }

    for afterstates in [false, true] {
        let root = HistoryTree::new(Lottery(false), (ZeroSum(-1.), ZeroSum(1.)));
        let mut moves = vec![9];
        root.legal_actions(&mut moves);
        assert_eq!(moves, [9, 1, 2]);
        let mut search = Search::new(
            root,
            Config {
                afterstates,
                ..Config::default()
            },
        );
        search.begin(Spec::halving(16)).unwrap();
        run(&mut search, 4, &mut Uniform);
        // Surviving weights 1:3 with edge returns +1/4 and -1/4.
        assert_eq!(search.outcome().value(), ZeroSum(-0.125));
        assert_eq!(search.outcome().bounds_for(0), Some((-0.125, -0.125)));
        assert_eq!(search.advance(0), Err(Error::UnknownAction));
        search.advance(1).unwrap();
        assert_eq!(search.root_state().outcome(), Some(ZeroSum(1.)));
        assert_eq!(search.outcome().value(), ZeroSum(1.));
    }
}
