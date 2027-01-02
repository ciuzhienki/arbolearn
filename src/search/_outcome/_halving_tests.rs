//! Observe sequential halving only through public outcome and request methods.

use crate::_testing::{
    Uniform,
    dice::{Dice, SAFE},
    tictactoe::TicTacToe,
};
use crate::driver::Evaluator;
use crate::game::Game;
use crate::search::_tests::run;
use crate::search::{Config, Noise, Request, RootPolicy, Search, Spec};

type Board = TicTacToe;

fn answer(search: &mut Search<Board>, req: Request<Board>) {
    let mut replies = Vec::new();
    Uniform.evaluate(&[&req.state], &mut replies);
    search
        .resolve(req.token, replies[0].as_evaluation())
        .unwrap();
}

fn start(budget: u32) -> Search<Board> {
    configured(budget, false)
}

fn configured(budget: u32, reconsider: bool) -> Search<Board> {
    let mut search = Search::new(
        Board::default(),
        Config {
            reconsider,
            ..Config::default()
        },
    );
    search
        .begin(Spec {
            noise: Noise::Zero,
            exclude: vec![0, 3],
            root: RootPolicy::Halving { candidates: 4 },
            ..Spec::halving(budget)
        })
        .unwrap();
    assert!(search.outcome().halving().is_none());
    assert!(search.outcome().survivor_scores().is_empty());
    let mut pending = Vec::new();
    search.step(1, &mut pending);
    assert!(search.outcome().halving().is_none());
    answer(&mut search, pending.pop().unwrap());
    search
}

#[test]
fn phase_changes_require_a_drained_barrier_and_preserve_the_original_candidates() {
    let mut search = start(12);
    let mut pending = Vec::new();
    let candidates = [1, 2, 4, 5];
    let phase = search.outcome().halving().unwrap();
    assert!(phase.candidates().eq(candidates));
    assert_eq!(phase.schedule(), [(4, 1), (2, 5)]);
    assert_eq!(phase.quota(), Some(1));
    assert_eq!(phase.survivor_count(), 4);
    assert_eq!(phase.phase_index(), 0);
    let mut initial = phase.survivors().collect::<Vec<_>>();
    initial.sort_unstable();
    assert_eq!(initial, candidates);

    search.step(32, &mut pending);
    assert_eq!(pending.len(), 4);
    let expired = pending.pop().unwrap();
    for req in pending.drain(..) {
        answer(&mut search, req);
    }
    search.step(32, &mut pending);
    assert!(pending.is_empty());
    assert_eq!(search.outcome().halving().unwrap().phase_index(), 0);
    search.cancel_request(expired.token).unwrap();
    search.step(32, &mut pending);
    assert_eq!(pending.len(), 1);
    answer(&mut search, pending.pop().unwrap());
    assert_eq!(search.outcome().visits(), (4, 4));
    assert_eq!(search.outcome().halving().unwrap().phase_index(), 0);

    search.step(1, &mut pending);
    let phase = search.outcome().halving().unwrap();
    assert_eq!(phase.phase_index(), 1);
    assert_eq!(phase.quota(), Some(5));
    assert_eq!(phase.survivor_count(), 2);
    assert!(phase.survivors().eq([1, 2]));
    assert!(phase.candidates().eq(candidates));
    answer(&mut search, pending.pop().unwrap());
    run(&mut search, 1, &mut Uniform);
    assert_eq!(search.outcome().visits(), (12, 12));
    assert_eq!(search.outcome().halving().unwrap().phase_index(), 1);
    search.advance(1).unwrap();
    assert!(search.outcome().halving().is_none());
}

#[test]
fn partial_rounds_and_zero_budgets_expose_the_actual_shortlist() {
    for (budget, schedule, width) in [
        (0, vec![], 4),
        (1, vec![(1, 1)], 4),
        (5, vec![(4, 1), (1, 2)], 1),
        (13, vec![(4, 1), (2, 5), (1, 6)], 1),
    ] {
        for packet in [1, 32] {
            let mut search = start(budget);
            run(&mut search, packet, &mut Uniform);
            let phase = search.outcome().halving().unwrap();
            assert_eq!(phase.schedule(), schedule);
            assert_eq!(phase.phase_index(), schedule.len().saturating_sub(1));
            assert_eq!(phase.quota(), schedule.last().map(|&(_, quota)| quota));
            assert_eq!(phase.survivor_count(), width);
            assert_eq!(phase.survivors().count(), width);
            assert_eq!(phase.candidates().count(), 4);
        }
    }
}

#[test]
fn no_shortlist_survives_a_restart_or_appears_at_a_chance_node() {
    for (root, exclude) in [
        (RootPolicy::Interior, vec![]),
        (RootPolicy::Halving { candidates: 0 }, vec![]),
        (RootPolicy::Halving { candidates: 4 }, (0..9).collect()),
    ] {
        let mut search = start(8);
        search
            .begin(Spec {
                root,
                exclude,
                ..Spec::halving(8)
            })
            .unwrap();
        assert!(search.outcome().halving().is_none());
        run(&mut search, 2, &mut Uniform);
        assert!(search.outcome().halving().is_none());
    }
    let mut dice = Dice::new(2);
    dice.play(SAFE);
    let mut search = Search::new(dice, Config::default());
    search.begin(Spec::halving(32)).unwrap();
    run(&mut search, 4, &mut Uniform);
    assert!(search.outcome().halving().is_none());
}

#[test]
fn a_cancelled_request_reopens_one_slot_in_a_delayed_cut() {
    let mut search = configured(12, true);
    let mut pending = Vec::new();
    search.step(32, &mut pending);
    assert_eq!(pending.len(), 4);
    for req in pending.drain(..) {
        answer(&mut search, req);
    }
    search.step(1, &mut pending);
    let first = pending.pop().unwrap();
    let view = search.outcome().halving().unwrap();
    assert_eq!(view.pending_cut(), Some(2));
    assert_eq!(view.survivor_count(), 4);
    assert_eq!(view.quota(), Some(5));
    for size in [1, 4, 32] {
        search.step(size, &mut pending);
        assert_eq!(pending.len(), 1);
        let request = pending.pop().unwrap();
        search.step(32, &mut pending);
        assert!(pending.is_empty());
        assert_eq!(search.outcome().visits(), (4, 6));
        search.cancel_request(request.token).unwrap();
        assert_eq!(search.outcome().visits(), (4, 5));
    }
    answer(&mut search, first);
    run(&mut search, 32, &mut Uniform);
    let view = search.outcome().halving().unwrap();
    assert_eq!(view.pending_cut(), None);
    assert_eq!(view.survivor_count(), 2);
    assert_eq!(search.outcome().visits(), (12, 12));
    for (action, n) in [(1, 5), (2, 5), (4, 1), (5, 1)] {
        assert_eq!(search.outcome().action_visits(action), Some((n, n)));
    }
}

#[test]
fn new_visits_control_the_cut_after_reuse_and_in_partial_rounds() {
    use crate::search::Statistics;
    for packet in [1, 2, 7, 32] {
        for budget in [4, 5, 6, 7, 11, 12, 13, 64] {
            let mut search = configured(9, true);
            run(&mut search, packet, &mut Uniform);
            search
                .begin(Spec {
                    noise: Noise::Zero,
                    statistics: Statistics::Keep,
                    exclude: vec![0, 3],
                    root: RootPolicy::Halving { candidates: 4 },
                    ..Spec::halving(budget)
                })
                .unwrap();
            run(&mut search, packet, &mut Uniform);
            assert_eq!(
                search.outcome().visits(),
                (u64::from(9 + budget), u64::from(budget))
            );
            let mut counts = [0_u64; 4];
            for count in crate::alloc::considered_visits(4, budget) {
                *counts.iter_mut().find(|n| **n == u64::from(count)).unwrap() += 1;
            }
            for (action, n) in [1, 2, 4, 5].into_iter().zip(counts) {
                assert_eq!(
                    search.outcome().action_visits(action).unwrap().1,
                    n,
                    "packet {packet}, budget {budget}"
                );
            }
        }
    }
}

#[test]
fn ranking_at_the_drained_cut_predicts_the_surviving_actions_without_routing() {
    use crate::_testing::Hashed;
    use crate::driver::lockstep_until;
    use crate::search::Transform;
    for transform in [Transform::Standardized, Transform::Gumbel] {
        for noise in [Noise::Drawn, Noise::Zero] {
            let mut s = Search::new(
                Board::default(),
                Config {
                    transform,
                    ..Config::default()
                },
            );
            s.begin(Spec {
                noise,
                exclude: vec![0, 3],
                root: RootPolicy::Halving { candidates: 4 },
                ..Spec::halving(12)
            })
            .unwrap();
            lockstep_until(
                std::slice::from_mut(&mut s),
                &mut Hashed,
                1,
                32,
                |_, out| out.visits().1 == 4,
            )
            .unwrap();
            let ranks = s.outcome().survivor_scores();
            assert_eq!(ranks.len(), 4);
            assert!(ranks.windows(2).all(|w| w[0].1 >= w[1].1));
            assert_eq!(s.outcome().survivor_scores(), ranks);
            let mut expected = [ranks[0].0, ranks[1].0];
            expected.sort_unstable();
            run(&mut s, 1, &mut Hashed);
            let mut actual = s
                .outcome()
                .halving()
                .unwrap()
                .survivors()
                .collect::<Vec<_>>();
            actual.sort_unstable();
            assert_eq!(actual, expected);
        }
    }
}
