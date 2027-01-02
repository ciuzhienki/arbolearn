//! Compare integer kernels against the independent board implementation and its ray table.

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use super::*;
use crate::{Config, Options, PASS, Position, Root, check, latency};
use arbolearn::rng::Rng;
use arbolearn_device::rollout::word;

fn legal(board: Othello, pgx: bool) -> Vec<u8> {
    let mut actions = vec![];
    if !pgx || (board.own() != 0 && board.opp() != 0 && board.own() | board.opp() != u64::MAX) {
        board.legal_moves(&mut actions);
    }
    actions
}

fn compare(board: Othello, v: &[f64], pi: &[Option<f64>], pgx: bool) {
    let allowed = legal(board, pgx);
    let expected = if allowed.is_empty() {
        f64::from(board.black_lead().signum())
    } else {
        0.
    };
    assert_eq!(v, [expected, -expected], "{board:?}");
    assert_eq!(pi.len(), 65);
    for (a, weight) in pi.iter().enumerate() {
        assert_eq!(
            *weight,
            allowed.contains(&(a as u8)).then_some(1.),
            "{board:?}"
        );
    }
}

fn verify(board: Othello, pgx: bool) {
    let root = predict(board, 7, u32::MAX, false, pgx, 65);
    compare(board, &root.value, &root.priors, pgx);
    for mv in legal(board, pgx) {
        let mut next = board;
        next.play(mv);
        let mut state = [0; 3];
        let mut r = [0.; 2];
        let mut v = [0.; 2];
        let mut w = [-1.; 65];
        let (player, d) = Model::predict(
            Request {
                row: 7,
                visit: 3,
                rollout_seed: 17,
                action: mv as usize,
            },
            &[0, pgx.into()],
            &root.state,
            &mut state,
            &mut r,
            &mut v,
            &mut w,
        );
        assert_eq!(r, [0., 0.]);
        assert_eq!((player, d), (next.to_move() as usize, 1.));
        assert_eq!(state, predict(next, 0, 0, false, pgx, 65).state.as_slice());
        assert!(w.iter().all(|x| matches!(x, -1. | 1.)));
        compare(next, &v, &w.map(|x| (x >= 0.).then_some(x)), pgx);
    }
}

fn game(rng: &mut Rng) -> Vec<Othello> {
    let mut board = Othello::new();
    let mut path = vec![board];
    while !board.is_over() {
        let turns = legal(board, false);
        board.play(turns[rng.index(turns.len()).unwrap()]);
        path.push(board);
    }
    path
}

#[test]
fn every_legal_edge_in_seeded_games_keeps_fixed_player_coordinates() {
    let mut rng = Rng::new(59);
    let mut returned_after_pass = false;
    for _ in 0..100 {
        for board in game(&mut rng) {
            returned_after_pass |= board.passes() == 1 && board.move_mask() != 0;
            for pgx in [true, false] {
                verify(board, pgx);
            }
        }
    }
    assert!(returned_after_pass);
}

#[test]
fn early_endings_and_two_passes_give_the_same_winner_at_different_depths() {
    for (own, opp) in [
        (1, 0),
        (0, 1),
        (0xFFFF_FFFF, 0xFFFF_FFFF_0000_0000),
        (1, !1u64),
    ] {
        for to_move in [0, 1] {
            let mut b = Othello::from_parts(own, opp, to_move, 0);
            let v = f64::from(b.black_lead().signum());
            for _ in 0..2 {
                verify(b, false);
                verify(b, true);
                assert_eq!(legal(b, false), [PASS]);
                assert_eq!(predict(b, 0, 0, false, true, 65).value, [v, -v]);
                assert_eq!(predict(b, 0, 0, true, false, 65).value, [v, -v]);
                b.play(PASS);
            }
            verify(b, false);
            assert_eq!(predict(b, 0, 0, false, false, 65).value, [v, -v]);
        }
    }
}

#[test]
fn sampling_uses_the_whole_word_and_a_stream_for_each_new_leaf() {
    // This stream starts with zero, which must be skipped with three legal actions.
    let seed = 449710063;
    assert_eq!(word(seed), (0, 0));
    assert_eq!(select_square(0b1011, seed).1, word(0).1);
    let mask = (1u64 << 63) | (1 << 31) | 8;
    for seed in 0..1024 {
        let (bit, next) = select_square(mask, seed);
        let (draw, after) = word(seed);
        assert_eq!(next, after);
        let rank = (u64::from(draw) * 3) >> 32;
        assert_eq!(bit.trailing_zeros(), [3, 31, 63][rank as usize]);
    }
    let mut outcomes = std::collections::BTreeSet::new();
    for i in 0..64 {
        let seed = stream(7, i, 0);
        assert_ne!(seed, stream(7, i, 1));
        let mut state = seed;
        let mut board = Othello::new();
        let start = board;
        while !board.is_over() {
            let slots = legal(board, false);
            let mv = if slots == [PASS] {
                PASS
            } else {
                let (draw, after) = word(state);
                state = after;
                let index = (u64::from(draw) * slots.len() as u64) >> 32;
                slots[index as usize]
            };
            board.play(mv);
        }
        let score = board.black_lead().signum();
        outcomes.insert(score);
        assert_eq!(
            evaluate(start.own(), start.opp(), 0, 0, true, seed, false),
            f64::from(score)
        );
    }
    assert!(outcomes.contains(&1) && outcomes.contains(&-1));
}

#[test]
fn histories_and_options_are_checked_before_timing() {
    for m in [0, 27, 64, 65, 255] {
        assert!(Position { moves: vec![m] }.board().is_err());
    }
    assert!(Position { moves: vec![19] }.board().is_ok());
    for pair in [
        ["--budget", "0"],
        ["--batch", "0"],
        ["--repeat", "0"],
        ["--workers", "0"],
        ["--transform", "invalid"],
        ["--compact", "--compare-slots"],
    ] {
        assert!(Options::parse([".", pair[0], pair[1]].into_iter().map(String::from)).is_err());
    }
    let opts = Options::parse(
        [".", "--two-passes", "--rollout"]
            .into_iter()
            .map(String::from),
    )
    .unwrap();
    assert!(opts.rollout && !opts.pgx);
    assert_eq!(latency(&mut [0., 4., 2.]), (2., 4.));
    assert_eq!(latency(&mut [0., 2., 4., 5.]), (3., 5.));
    let mut twenty: Vec<_> = (1..=20).rev().map(f64::from).collect();
    assert_eq!(latency(&mut twenty), (10.5, 19.));
    assert!(check(&[Othello::new()], &[-1]).is_err());
    assert!(check(&[Othello::new()], &[64]).is_err());
}

#[test]
fn paired_timings_check_each_seed_with_both_run_orders() {
    let options = Options::parse(
        [
            ".",
            "--compare-slots",
            "--budget",
            "9",
            "--repeat",
            "2",
            "--rollout",
        ]
        .into_iter()
        .map(String::from),
    )
    .unwrap();
    assert!(options.compare_slots);
    crate::measure(
        &options,
        &[
            Othello::new(),
            Position { moves: vec![19] }.board().unwrap(),
        ],
    )
    .unwrap();
}

#[test]
fn searches_replay_the_same_actions_from_the_same_streams() {
    let mut rng = Rng::new(17);
    let boards = game(&mut rng)
        .into_iter()
        .chain(game(&mut rng))
        .collect::<Vec<_>>();
    let roots = (0..boards.len()).map(Root::new).collect::<Vec<_>>();
    for (pgx, rollout) in [(false, false), (true, false), (true, true), (false, true)] {
        let model = crate::model(&boards, 918, rollout, pgx, false).unwrap();
        let config = Config {
            budget: 19,
            rollout_seed: 918,
            search_single_action: true,
            ..Config::default()
        };
        let cpu = model.search_columns(&roots, config, 2).unwrap();
        assert_eq!(model.search_actions(&roots, config, 1).unwrap(), cpu.action);
        #[cfg(feature = "cuda")]
        {
            let gpu = model.cuda(0);
            let mut batch = gpu.prepare(&roots, config).unwrap();
            let actual = batch.run_columns().unwrap();
            assert_eq!(actual.action, cpu.action);
            assert_eq!(actual.visits, cpu.visits);
            assert_eq!(batch.run_actions().unwrap(), cpu.action);
            for (xs, ys) in [
                (&actual.improved, &cpu.improved),
                (&actual.qvalues, &cpu.qvalues),
                (&actual.value, &cpu.value),
                (&actual.policy_value, &cpu.policy_value),
            ] {
                assert_eq!(xs.len(), ys.len());
                for (&x, &y) in xs.iter().zip(ys) {
                    assert!((x - y).abs() <= 1e-10, "{x} vs {y}");
                }
            }
        }
    }
}

#[test]
fn rounded_halving_scores_keep_the_same_survivors() {
    // Visit 33 of row 124 in the 20-position corpus used to choose a different branch on CUDA. Shift the stream so the regression takes only one tree.
    let board = Position {
        moves: vec![
            44, 43, 18, 53, 52, 19, 42, 51, 62, 21, 20, 37, 60, 10, 14, 9, 34, 58, 11, 4,
        ],
    }
    .board()
    .unwrap();
    let seed = word(124).0 ^ word(0).0;
    assert_eq!(stream(seed, 0, 32), stream(0, 124, 32));
    let model = crate::model(&[board], seed, true, true, false).unwrap();
    let config = Config {
        budget: 128,
        rollout_seed: seed,
        ..Config::default()
    };
    let roots = [Root::new(0)];
    let cpu = model.search_columns(&roots, config, 1).unwrap();
    // The old leader-relative score tied all seven near -1/3. The affine rule ranks the stored Q values, including their low bits. At the first cut 3, 46, 50, and 59 have the larger Q, with room for three of them beside 2 and 45. Prefer earlier slots on ties.
    let mut visits = [0; 65];
    for action in [0, 1, 17, 38, 59] {
        visits[action] = 3;
    }
    for action in [2, 3, 50] {
        visits[action] = 9;
    }
    for (action, total) in [(45, -8.), (46, -6.)] {
        visits[action] = 43;
        assert!((cpu.action_estimate(0, action, 0).unwrap().q * 43. - total).abs() < 1e-12);
    }
    assert_eq!(cpu.visits, visits);
    assert_eq!(cpu.action, [46]);
    #[cfg(feature = "cuda")]
    {
        let gpu = model.cuda(0);
        let report = gpu.search_columns(&roots, config).unwrap();
        assert_eq!(report.visits, cpu.visits);
        assert_eq!(report.action, cpu.action);
        assert_eq!(gpu.search_actions(&roots, config).unwrap(), cpu.action);
    }
}

fn compare_slots(boards: &[Othello], pgx: bool, rollout: bool) {
    let roots = (0..boards.len()).map(Root::new).collect::<Vec<_>>();
    let config = Config {
        budget: 37,
        rollout_seed: 221,
        search_single_action: true,
        ..Config::default()
    };
    let wide = crate::model(boards, 221, rollout, pgx, false).unwrap();
    let narrow = crate::model(boards, 221, rollout, pgx, true).unwrap();
    let reference = wide.search_columns(&roots, config, 1).unwrap();
    let compact = narrow.search_columns(&roots, config, 2).unwrap();
    assert_eq!(compact.actions, crate::slots(boards, true));
    assert!(compact.actions < reference.actions);
    let mut chosen = compact.action.clone();
    crate::decode(boards, &mut chosen).unwrap();
    assert_eq!(chosen, reference.action);
    assert_eq!(compact.value, reference.value);
    assert_eq!(compact.policy_value, reference.policy_value);
    for (row, &board) in boards.iter().enumerate() {
        let actions = legal(board, pgx);
        for (rank, &mv) in actions.iter().enumerate() {
            let a = row * compact.actions + rank;
            let b = row * reference.actions + usize::from(mv);
            assert_eq!(compact.visits[a], reference.visits[b]);
            assert_eq!(compact.improved[a], reference.improved[b]);
            assert_eq!(
                compact.qvalues[2 * a..2 * a + 2],
                reference.qvalues[2 * b..2 * b + 2]
            );
        }
        let end = (row + 1) * compact.actions;
        let start = row * compact.actions + actions.len();
        assert!(compact.visits[start..end].iter().all(|&x| x == 0));
        assert!(compact.improved[start..end].iter().all(|&x| x == 0.));
    }
    #[cfg(feature = "cuda")]
    {
        let gpu = narrow.cuda(0);
        let actual = gpu.search_columns(&roots, config).unwrap();
        assert_eq!(actual.action, compact.action);
        assert_eq!(actual.visits, compact.visits);
        for (x, y) in actual
            .improved
            .iter()
            .zip(&compact.improved)
            .chain(actual.qvalues.iter().zip(&compact.qvalues))
            .chain(actual.policy_value.iter().zip(&compact.policy_value))
            .chain(actual.value.iter().zip(&compact.value))
        {
            assert!((x - y).abs() <= 1e-10, "{x} vs {y}");
        }
    }
}

#[test]
fn compact_and_board_slots_match_with_passes_and_terminals() {
    let mut rng = Rng::new(505);
    let boards = game(&mut rng).into_iter().skip(20).collect::<Vec<_>>();
    for pgx in [true, false] {
        compare_slots(&boards, pgx, true);
        compare_slots(&boards, pgx, false);
    }
    let mut full = Othello::from_parts(1, !1, 1, 0);
    let mut actions = [0];
    crate::decode(&[full], &mut actions).unwrap();
    assert_eq!(actions, [64]);
    assert_eq!(crate::slots(&[full], true), 1);
    compare_slots(&[full], false, true);
    full.play(PASS);
    compare_slots(&[full], false, true);
    assert!(crate::decode(&[full], &mut [1]).is_err());
    assert!(crate::decode(&[Othello::new()], &mut [4]).is_err());
}
