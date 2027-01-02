use super::*;

fn fixture() -> Provider<'static> {
    Provider {
        model: &Model::Fixture,
        work: Work {
            seen: Some(Default::default()),
            ..Work::default()
        },
    }
}

#[test]
fn partial_batches_skip_terminals_and_preserve_movers() {
    let first = Othello::new();
    let mut second = first;
    second.play(19);
    let terminal = Othello {
        own: 1,
        opp: !1,
        to_move: 1,
        passes: 0,
    };
    let mut p = fixture();
    let mut boards = vec![first; network::LIMIT];
    boards.extend([terminal, second, terminal, first, terminal]);
    let leaves = p.batch(&boards);
    assert_eq!(p.work.calls, [network::LIMIT, 2]);
    assert_eq!(p.work.waves, 1);
    assert_eq!(p.work.terminal, 3);
    assert_eq!(p.work.seen.as_ref().unwrap().len(), 2);
    for (i, leaf) in leaves.iter().enumerate() {
        assert_eq!(leaf.board, boards[i]);
        if leaf.board == terminal {
            assert!(leaf.legal.is_empty());
            assert_eq!(leaf.value, 1.);
        } else {
            assert_eq!(leaf.value, f64::from(boards[i].black_lead()) / 64.);
        }
    }
    p.batch(&[terminal]);
    assert_eq!(p.work.waves, 2);
    assert_eq!(p.work.terminal, 4);
    assert_eq!(p.work.calls, [network::LIMIT, 2]);
}

#[test]
fn accounting_includes_the_root_and_uses_no_padding() {
    let first = Othello::new();
    let mut second = first;
    second.play(19);
    let mut third = second;
    third.play(18);
    for name in ["T16", "R4", "M16", "Z", "A", "K25", "K1", "F4", "F8"] {
        let mut p = fixture();
        let single = play(&mut p, &[first, second, third], &[4, 5, 6], name, 32, 1);
        let calls = p.work.calls.len();
        assert_eq!(p.work.terminal, 0);
        let nominal = match name {
            "Z" => 0,
            "A" => 4 + 3 + 4,
            _ => 96,
        };
        assert_eq!(p.work.calls.iter().sum::<usize>(), 3 + nominal);
        assert_eq!(
            single.iter().map(|d| d.transitions as usize).sum::<usize>(),
            nominal
        );
        if name.starts_with(['K', 'F', 'A']) {
            let mut p = fixture();
            let batch = play(&mut p, &[first, second, third], &[4, 5, 6], name, 32, 32);
            assert_eq!(batch, single);
            assert_eq!(p.work.calls.iter().sum::<usize>(), 3 + nominal);
            assert!(p.work.calls.len() < calls);
        }
    }
}

#[test]
fn minimum_input_for_all_methods_is_two_actions() {
    assert!(std::panic::catch_unwind(|| position("1 2 0 0")).is_err());
    assert!(std::panic::catch_unwind(|| position("2 1 1 0")).is_err());
}

#[test]
fn first_proved_win_is_a_valid_optimum() {
    let mut board = Othello::new();
    for _ in 0..53 {
        let mut moves = Vec::new();
        board.legal_moves(&mut moves);
        board.play(moves[0]);
    }
    let full = enumerate(&[board], false);
    let early = enumerate(&[board], true);
    let optimum = full[0].iter().map(|p| p.1).max().unwrap();
    assert_eq!(
        early[0],
        [*full[0].iter().find(|p| p.1 == optimum).unwrap()]
    );
}

#[test]
fn reports_keep_separate_shape_and_root_records() {
    let mut out = Vec::new();
    let board = Othello::new();
    query(
        &mut out,
        &Model::Fixture,
        &[board; 2],
        "sample K25 32 8 1 1 4 true",
    )
    .unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.starts_with("Q\tsample\t"));
    assert!(text.contains("\nR\tsample\t1\t"));
    assert!(text.ends_with("END\tsample\n"));
}
