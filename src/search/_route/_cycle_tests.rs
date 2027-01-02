//! A return to an ancestor can be legal until a later repetition on this path.

use crate::_testing::Uniform;
use crate::game::{Game, Step, ZeroSum};
use crate::search::_graph::assert_drained_graph;
use crate::search::_tests::run;
use crate::search::{
    Config, Evaluation, Interior, Noise, RootPolicy, Search, Spec, Statistics, StopReason,
    Transform,
};

#[derive(Clone)]
struct Repeat {
    depth: u8,
    entry: u8,
    period: u8,
}

impl Game for Repeat {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, moves: &mut Vec<u8>) {
        moves.extend([0, 1]);
    }

    fn play(&mut self, _: u8) {
        self.depth += 1;
    }

    fn try_play(&mut self, action: u8) -> Step<ZeroSum> {
        if self.depth + 1 == self.entry + 2 * self.period {
            return Step::Terminal(ZeroSum(-1.));
        }
        self.play(action);
        Step::Legal
    }

    fn outcome(&self) -> Option<ZeroSum> {
        None
    }

    fn key(&self) -> Option<u128> {
        let id = if self.depth < self.entry {
            self.depth
        } else {
            self.entry + (self.depth - self.entry) % self.period
        };
        Some(u128::from(id))
    }
}

#[test]
fn a_transposition_to_an_ancestor_reaches_the_repetition_rule() {
    for entry in [0, 1] {
        for period in [1, 2, 4] {
            for k in [1, 3, 16] {
                for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 2 }] {
                    let mut tree = Search::new(
                        Repeat {
                            depth: 0,
                            entry,
                            period,
                        },
                        Config::default(),
                    );
                    for statistics in [Statistics::Reset, Statistics::Keep, Statistics::Reset] {
                        let description = format!("{entry} {period} {k} {root:?} {statistics:?}");
                        tree.begin(Spec {
                            root,
                            noise: Noise::Zero,
                            statistics,
                            ..Spec::halving(64)
                        })
                        .unwrap();
                        run(&mut tree, k, &mut Uniform);
                        let result = tree.outcome();
                        assert_eq!(
                            result.stop_reason(),
                            Some(StopReason::Budget),
                            "{description}"
                        );
                        assert_eq!(result.visits().1, 64, "{description}");
                        assert_eq!(
                            result.node_count(),
                            usize::from(entry + period),
                            "{description}"
                        );
                        assert!(!tree.store.path.is_empty(), "{description}");
                        assert!(result.value().0 < 0., "{description}");
                        assert_drained_graph(&tree);
                    }
                }
            }
        }
    }
}

#[test]
fn root_exclusions_stay_at_the_root_when_its_node_recurs_deeper() {
    use crate::_testing::shuttle::{Repetition, STAY, Shuttle};

    // Make the target uniform so every eligible move receives visits, even after a long line has reached a terminal.
    let config = Config {
        transform: Transform::Gumbel,
        sigma: crate::alloc::Sigma {
            c_scale: 0.,
            ..Default::default()
        },
        ..Config::default()
    };
    let mut search = Search::new(Shuttle::new(Repetition::Threefold), config);
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            exclude: vec![STAY],
            ..Spec::halving(64)
        })
        .unwrap();
    run(&mut search, 1, &mut Uniform);
    let (completed, first) = search.outcome().action_visits(STAY).unwrap();
    assert_eq!(first, 0);
    assert!(
        completed > 0,
        "the shared node should use STAY inside a path"
    );
    assert_ne!(search.outcome().played_action(), Some(STAY));
    let root = search.root;
    let len = search.store.node(root).unwrap().len;
    let stay = (0..len)
        .find(|&e| search.store.action(root, e) == Some(STAY))
        .unwrap();
    let mut out = Vec::new();
    search.allocate_tracker(root, true, 300, &[], &[], &mut out);
    assert!(out.iter().all(|&(e, _)| e != stay), "{out:?}");
    search.allocate_tracker(root, false, 300, &[], &[], &mut out);
    assert!(out.iter().any(|&(e, x)| e == stay && x > 0), "{out:?}");
}

// The first action ends the path. The second can cross the root twice before the repetition rule ends it.
#[derive(Clone, Default)]
struct ReturnToRoot(bool);

impl Game for ReturnToRoot {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, moves: &mut Vec<u8>) {
        moves.extend([0, 1]);
    }

    fn play(&mut self, _: u8) {
        self.0 = true;
    }

    fn try_play(&mut self, action: u8) -> Step<ZeroSum> {
        if action == 0 || self.0 {
            return Step::Terminal(ZeroSum(0.));
        }
        self.play(action);
        Step::Legal
    }

    fn outcome(&self) -> Option<ZeroSum> {
        None
    }

    fn key(&self) -> Option<u128> {
        Some(0)
    }
}

#[test]
fn one_remaining_path_can_overturn_the_visit_leader_on_its_first_cycle() {
    for interior in [
        Interior::Uct { c: 1. },
        Interior::Puct {
            c: 1.,
            fpu: 0.,
            loss: None,
        },
    ] {
        for stop_when_decided in [false, true] {
            let mut tree = Search::new(
                ReturnToRoot::default(),
                Config {
                    interior,
                    stop_when_decided,
                    ..Config::default()
                },
            );
            tree.begin(Spec {
                root: RootPolicy::Interior,
                noise: Noise::Zero,
                ..Spec::halving(2)
            })
            .unwrap();
            let mut requests = Vec::new();
            tree.step(1, &mut requests);
            tree.resolve(
                requests.pop().unwrap().token,
                Evaluation {
                    actions: &[0, 1],
                    priors: &[1., 1.],
                    value: ZeroSum(0.),
                },
            )
            .unwrap();
            assert_eq!(tree.step(1, &mut requests).placed, 1);
            assert_eq!(tree.outcome().played_action(), Some(0));
            assert_eq!(tree.outcome().visits(), (1, 1));
            assert_eq!(tree.outcome().stop_reason(), None);
            run(&mut tree, 1, &mut Uniform);
            let result = tree.outcome();
            assert_eq!(result.stop_reason(), Some(StopReason::Budget));
            assert_eq!(result.visits(), (3, 2));
            assert_eq!(result.action_visits(0), Some((1, 1)));
            assert_eq!(result.action_visits(1), Some((2, 1)));
            assert_eq!(result.played_action(), Some(1));
            assert_drained_graph(&tree);
        }
    }
}

#[test]
fn a_single_eligible_action_needs_no_vote_bound_even_with_a_key() {
    for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 1 }] {
        for search_single_action in [false, true] {
            let mut tree = Search::new(
                ReturnToRoot::default(),
                Config {
                    interior: Interior::Uct { c: 1. },
                    search_single_action,
                    stop_when_decided: true,
                    ..Config::default()
                },
            );
            tree.begin(Spec {
                root,
                exclude: vec![1],
                ..Spec::halving(8)
            })
            .unwrap();
            run(&mut tree, 1, &mut Uniform);
            let reason = if search_single_action {
                StopReason::Decided
            } else {
                StopReason::SingleAction
            };
            assert_eq!(tree.outcome().stop_reason(), Some(reason));
            assert_eq!(tree.outcome().visits().1, u64::from(search_single_action));
            assert_eq!(tree.outcome().played_action(), Some(0));
        }
    }
}

#[test]
fn gumbel_score_separation_needs_a_bound_on_repeated_root_visits() {
    fn play<G: Game<Utility = ZeroSum>>(game: G, stop_when_decided: bool) -> (G::Action, u64) {
        let actions = crate::_testing::legal(&game);
        let mut priors = vec![1.; actions.len()];
        priors[0] = 16.;
        let mut tree = Search::new(
            game,
            Config {
                transform: Transform::Gumbel,
                sigma: crate::alloc::Sigma {
                    c_scale: 0.,
                    ..Default::default()
                },
                stop_when_decided,
                ..Config::default()
            },
        );
        tree.begin(Spec {
            root: RootPolicy::Halving { candidates: 2 },
            noise: Noise::Zero,
            ..Spec::halving(2)
        })
        .unwrap();
        let mut requests = Vec::new();
        tree.step(1, &mut requests);
        tree.resolve(
            requests.pop().unwrap().token,
            Evaluation {
                actions: &actions,
                priors: &priors,
                value: ZeroSum(0.),
            },
        )
        .unwrap();
        run(&mut tree, 1, &mut Uniform);
        (
            tree.outcome().played_action().unwrap(),
            tree.outcome().visits().1,
        )
    }
    let game = crate::_testing::othello::Othello::new();
    let (winner, visits) = play(game, false);
    assert_eq!(visits, 2);
    assert_eq!(play(game, true), (winner, 1));
    for stop in [false, true] {
        assert_eq!(play(ReturnToRoot::default(), stop), (0, 2));
    }
}

#[derive(Clone, Default)]
struct LoopWithExit {
    looped: bool,
    exited: bool,
}

impl Game for LoopWithExit {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, moves: &mut Vec<u8>) {
        moves.extend([0, 1, 2]);
    }

    fn play(&mut self, action: u8) {
        if action == 2 {
            self.exited = true;
        } else {
            self.looped = true;
        }
    }

    fn try_play(&mut self, action: u8) -> Step<ZeroSum> {
        if self.exited || (self.looped && action != 2) {
            return Step::Terminal(ZeroSum(0.));
        }
        self.play(action);
        Step::Legal
    }

    fn outcome(&self) -> Option<ZeroSum> {
        None
    }

    fn key(&self) -> Option<u128> {
        Some(u128::from(self.exited))
    }
}

#[test]
fn a_pending_path_counts_only_its_first_root_edge_until_resolution() {
    let mut tree = Search::new(
        LoopWithExit::default(),
        Config {
            interior: Interior::Uct { c: 1. },
            stop_when_decided: true,
            ..Config::default()
        },
    );
    tree.begin(Spec {
        root: RootPolicy::Interior,
        noise: Noise::Zero,
        exclude: vec![2],
        ..Spec::halving(2)
    })
    .unwrap();
    let answer = Evaluation {
        value: ZeroSum(0.),
        actions: &[0, 1, 2],
        priors: &[0.01, 0.01, 1.],
    };
    let mut requests = Vec::new();
    tree.step(1, &mut requests);
    tree.resolve(requests.pop().unwrap().token, answer).unwrap();
    assert_eq!(tree.step(1, &mut requests).placed, 1);
    let request = requests.pop().unwrap();
    assert!(request.state.looped && request.state.exited);
    assert_eq!(tree.in_flight(), 1);
    assert_eq!(tree.outcome().visits(), (0, 1));
    assert!(!tree.decided());
    tree.resolve(request.token, answer).unwrap();
    assert_eq!(tree.outcome().visits(), (2, 1));
    assert_eq!(tree.outcome().action_visits(2), Some((1, 0)));
    assert!(!tree.decided());
    run(&mut tree, 1, &mut Uniform);
    assert_eq!(tree.outcome().stop_reason(), Some(StopReason::Budget));
    assert_drained_graph(&tree);
}

#[test]
fn withdrawing_a_request_across_a_root_cycle_returns_exactly_one_visit() {
    use crate::search::Error;

    let answer = Evaluation {
        value: ZeroSum(0.25),
        actions: &[0, 1, 2],
        priors: &[0.01, 0.01, 1.],
    };
    for all in [true, false] {
        let mut tree = Search::new(LoopWithExit::default(), Config::default());
        tree.begin(Spec {
            noise: Noise::Zero,
            exclude: vec![2],
            ..Spec::halving(1)
        })
        .unwrap();
        let mut requests = vec![];
        tree.step(1, &mut requests);
        tree.resolve(requests.pop().unwrap().token, answer).unwrap();
        // The root mask forces a return to the same node. Only there may the search take the high-prior exit.
        for cancel in [true, false] {
            assert_eq!(tree.step(1, &mut requests).placed, 1);
            let request = requests.pop().unwrap();
            assert!(request.state.looped && request.state.exited);
            assert_eq!(tree.pending_requests(), 1);
            assert_eq!(tree.outcome().visits(), (0, 1));
            assert_eq!(tree.outcome().action_visits(2), Some((0, 0)));
            assert_ne!(tree.outcome().played_action(), Some(2));
            if cancel {
                if all {
                    tree.cancel();
                } else {
                    tree.cancel_request(request.token).unwrap();
                }
                assert_eq!(tree.outcome().visits(), (0, 0));
                assert!(matches!(
                    tree.resolve(request.token, answer),
                    Err(Error::StaleToken | Error::UnknownToken)
                ));
            } else {
                tree.resolve(request.token, answer).unwrap();
                let result = tree.outcome();
                assert_eq!(result.visits(), (2, 1));
                assert_eq!(result.action_visits(2), Some((1, 0)));
                assert_ne!(result.played_action(), Some(2));
                assert_eq!(result.stop_reason(), Some(StopReason::Budget));
            }
            assert_drained_graph(&tree);
        }
    }
}
