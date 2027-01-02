//! A lower bound can change eligibility even on the last visit.

use super::*;

#[test]
fn lower_bound_can_admit_a_winning_rival_on_the_last_visit() {
    let play = |share, stop_when_decided| {
        // O draws at 0 and wins immediately at 1. The prior ratio sends eight visits to the draw before the first visit to the win.
        let game = crate::_testing::Tree(TicTacToe {
            cells: [0, 0, 1, 1, 2, 2, 1, 2, 1],
            to_move: 1,
        });
        let config = Config {
            interior: Interior::Puct {
                c: 1.,
                fpu: 0.,
                loss: None,
            },
            lower_bound: Some(LowerBound { level: 1., share }),
            stop_when_decided,
            ..Config::default()
        };
        let mut search = Search::new(game, config);
        search
            .begin(Spec {
                root: RootPolicy::Interior,
                ..Spec::halving(9)
            })
            .unwrap();
        let mut requests = Vec::new();
        search.step(1, &mut requests);
        search
            .resolve(
                requests.pop().unwrap().token,
                Evaluation {
                    actions: &[0, 1],
                    priors: &[8.5, 1.],
                    value: ZeroSum(0.),
                },
            )
            .unwrap();
        run(&mut search, 1, &mut crate::_testing::Uniform);
        let out = search.outcome();
        (out.played_action(), out.stop_reason(), out.visits().1)
    };
    let share = 0.125_f64;
    for s in [share.next_down(), share, share.next_up()] {
        let expected = if s <= share { Some(1) } else { Some(0) };
        let full = play(s, false);
        assert_eq!(full, (expected, Some(StopReason::Budget), 9));
        let early = play(s, true);
        if s <= share {
            assert_eq!(early, full);
        } else {
            assert_eq!(early, (expected, Some(StopReason::Decided), 8));
        }
    }
}

#[test]
fn lower_bound_uses_the_readout_rounding_for_kept_visits() {
    let rule = LowerBound {
        level: 0.,
        share: 0.5,
    };
    let cutoff = 1_u64 << 54;
    // The count one below the threshold rounds up to equality in f64.
    assert!(!rule.below_share(cutoff - 1, 2 * cutoff));
    assert!(rule.below_share(cutoff - 2, 2 * cutoff));
}
