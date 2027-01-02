//! Search past a proven recommendation when the teacher also needs its payoff.

use super::*;

#[test]
fn finite_teachers_recover_the_minimax_return_after_the_play_is_settled() {
    let mut open = 0;
    let mut total = 0;
    for board in tic_tac_toe_positions() {
        let mut actions = Vec::new();
        board.legal_moves(&mut actions);
        if actions.len() != 3 {
            continue;
        }
        // The root may know a winning move outside the new support.
        // Mask the first legal move and reuse the tree in the second run.
        let mut ordinary = Search::new(Bounded(board), Config::default());
        ordinary
            .begin(spec(Some(64), RootPolicy::Interior))
            .unwrap();
        run(&mut ordinary, 1, &mut Uniform);
        let decision = ordinary.outcome();
        open += usize::from(
            decision.stop_reason() == Some(StopReason::Solved)
                && decision.proof().is_none()
                && decision.policy_value() != Some(ZeroSum(f64::from(board.minimax()))),
        );
        for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 2 }] {
            let mut search = Search::new(
                Bounded(board),
                Config {
                    search_single_action: true,
                    ..Config::default()
                },
            );
            for skip in 0..=1 {
                let mut settings = spec(Some(64), root);
                settings.exclude.extend(actions.iter().take(skip));
                search.begin(settings).unwrap();
                run(&mut search, if skip == 0 { 1 } else { 3 }, &mut Uniform);
                let q = |a| {
                    let mut next = board;
                    next.play(a);
                    next.minimax()
                };
                let best = actions.iter().copied().skip(skip).map(q).max().unwrap();
                let out = search.outcome();
                let chosen = out.played_action().unwrap();
                let why = || (board, root, skip, out.stop_reason(), out.actions());
                assert!(
                    actions.iter().skip(skip).any(|&a| a == chosen),
                    "{:?}",
                    why()
                );
                assert_eq!(q(chosen), best, "{:?}", why());
                assert_eq!(
                    out.policy_value(),
                    Some(ZeroSum(f64::from(best))),
                    "{:?}",
                    why()
                );
                total += 1;
            }
        }
    }
    assert!(open > 0);
    assert!(total > 1000);
}

// At the root, action 1 is the last candidate by prior. Once we know
// its first child it guarantees player 0 the maximum. The second child
// can still change player 1's value. Action 0 can tie the maximum.
#[derive(Clone, Copy, Debug)]
enum Offer {
    Root,
    Choose,
    Paid(f64, f64),
}
type Pair = crate::game::GeneralSum<2>;

impl Game for Offer {
    type Action = u8;
    type Utility = Pair;

    fn to_move(&self) -> Player {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.outcome().is_none() {
            out.extend([0, 1]);
        }
    }

    fn play(&mut self, action: u8) {
        *self = match (*self, action) {
            (Self::Root, 1) => Self::Choose,
            (Self::Root, 0) => Self::Paid(1., 0.25),
            (Self::Choose, 0) => Self::Paid(1., -0.5),
            (Self::Choose, 1) => Self::Paid(0., 1.),
            _ => panic!(),
        }
    }

    fn outcome(&self) -> Option<Pair> {
        if let &Self::Paid(a, b) = self {
            Some(crate::game::GeneralSum([a, b]))
        } else {
            None
        }
    }

    fn utility_range(&self) -> Option<(Pair, Pair)> {
        Some((
            crate::game::GeneralSum([-1.; 2]),
            crate::game::GeneralSum([1.; 2]),
        ))
    }
}

struct PreferFirst;
impl Evaluator<Offer> for PreferFirst {
    fn evaluate(&mut self, batch: &[&Offer], out: &mut Vec<crate::driver::Evaluated<u8, Pair>>) {
        out.extend(batch.iter().map(|_| crate::driver::Evaluated {
            value: crate::game::GeneralSum([0.; 2]),
            actions: vec![0, 1],
            priors: vec![0.9, 0.1],
        }));
    }
}

#[test]
fn refine_the_settled_move_even_outside_the_shortlist_in_a_general_sum_tie() {
    for root in [
        RootPolicy::Interior,
        RootPolicy::Halving { candidates: 1 },
        RootPolicy::Halving { candidates: 2 },
        RootPolicy::Halving { candidates: 0 },
    ] {
        for packet in [1, 4] {
            let mut search = Search::new(
                Offer::Root,
                Config {
                    search_single_action: true,
                    ..Config::default()
                },
            );
            let mut seed = spec(Some(2), RootPolicy::Interior);
            seed.exclude.push(0);
            search.begin(seed).unwrap();
            run(&mut search, 1, &mut PreferFirst);
            let before = search.outcome();
            assert_eq!(
                before.action_bounds(1, 0),
                Some((1., 1.)),
                "{:?}",
                before.actions()
            );
            assert_eq!(before.action_bounds(1, 1), Some((-1., 1.)));
            assert_eq!(before.proof(), None);
            search.begin(spec(Some(8), root)).unwrap();
            run(&mut search, packet, &mut PreferFirst);
            let out = search.outcome();
            let why = || (root, packet, out.stop_reason(), out.actions());
            assert_eq!(out.played_action(), Some(1), "{:?}", why());
            assert_eq!(out.action_visits(0).unwrap().1, 0, "{:?}", why());
            if root == (RootPolicy::Halving { candidates: 0 }) {
                assert_eq!(out.action_visits(1).unwrap().1, 0, "{:?}", why());
                assert_eq!(out.action_bounds(1, 1), Some((-1., 1.)));
                continue;
            }
            assert_eq!(out.stop_reason(), Some(StopReason::Solved), "{:?}", why());
            assert_eq!(out.action_bounds(1, 1), Some((-0.5, -0.5)), "{:?}", why());
            assert_eq!(
                out.policy_value(),
                Some(crate::game::GeneralSum([1., -0.5])),
                "{:?}",
                why()
            );
            // Tied moves may differ on the other player's return.
            assert_eq!(out.proof(), None);
        }
    }
}
