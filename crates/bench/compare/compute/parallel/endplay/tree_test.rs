//! Compare the shared batches with separate searches holding actual boards.

use super::*;
use crate::board::PASS;

fn row(board: Othello) -> Leaf {
    let mut legal = vec![];
    let score = if terminal(board) {
        value(board)
    } else {
        board.legal_moves(&mut legal);
        f64::from(board.black_lead()) / 64.
    };
    Leaf {
        board,
        legal: legal
            .into_iter()
            .map(|a| (a, 1. + f32::from(a % 11)))
            .collect(),
        value: score,
    }
}

#[derive(Default)]
struct Tape(Vec<Vec<Othello>>);

impl Predict for Tape {
    fn batch(&mut self, boards: &[Othello]) -> Vec<Leaf> {
        assert!(!boards.is_empty());
        self.0.push(boards.to_vec());
        boards.iter().copied().map(row).collect()
    }
}

type State = (Othello, u32);

fn predict(leaf: &Leaf, depth: u32) -> Prediction<State, Move, ZeroSum> {
    if leaf.legal.is_empty() {
        return Prediction::Terminal(ZeroSum(leaf.value));
    }
    Prediction::Decision {
        handle: (leaf.board, depth),
        player: leaf.board.to_move,
        value: ZeroSum(leaf.value),
        actions: leaf.legal.iter().map(|&(a, _)| a).collect(),
        priors: leaf.legal.iter().map(|&(_, p)| p).collect(),
    }
}

#[derive(Default)]
struct Single {
    depth: u32,
    requests: Vec<Othello>,
}

impl Evaluator<State, Move, ZeroSum> for Single {
    fn evaluate(
        &mut self,
        batch: &[&Input<State, Move>],
        out: &mut Vec<Transition<State, Move, ZeroSum>>,
    ) {
        assert_eq!(batch.len(), 1);
        let (mut board, depth) = batch[0].parent;
        board.play(batch[0].action);
        self.requests.push(board);
        self.depth = self.depth.max(depth + 1);
        out.push(Transition {
            reward: ZeroSum(0.),
            discount: 1.,
            child: predict(&row(board), depth + 1),
        });
    }
}

#[test]
fn same_predictions_and_decisions_as_single_searches() {
    let mut b = Othello::new();
    let start = row(b);
    b.play(19);
    let white = row(b);
    for i in 1..18 {
        let legal = row(b).legal;
        b.play(legal[(i * 7) % legal.len()].0);
    }
    let roots = [start, white, row(b)];
    assert!(roots[2].legal.len() > 4);
    let seeds = [13, 0, u64::MAX];
    for budget in [32, 128] {
        for name in [
            "T16", "T4", "V16", "V4", "U16", "U4", "P16", "P4", "Q16", "Q4", "R16", "R4", "M16",
            "M4", "W16",
        ] {
            let mut tape = Tape::default();
            let decisions = decide(&mut tape, &roots, &seeds, name, budget);
            assert_eq!(decisions.len(), roots.len());
            assert_eq!(tape.0.len(), budget);
            assert!(tape.0.iter().all(|batch| batch.len() == roots.len()));
            for (i, decision) in decisions.iter().enumerate() {
                let rule = match name.as_bytes()[0] {
                    b'M' => Method::Greedy,
                    b'W' => Method::Redraw,
                    _ => Method::Mean,
                };
                let alias = name.replace(['W', 'M'], "T");
                redraw::select(rule);
                let (config, spec) = method::plan(&alias, budget as u32, seeds[i]);
                let mut tree = ModelSearch::new(&predict(&roots[i], 0), config).unwrap();
                tree.begin(spec).unwrap();
                let mut single = Single::default();
                model::single(&mut tree, &mut single, 1, || false).unwrap();
                assert!(
                    single
                        .requests
                        .iter()
                        .copied()
                        .eq(tape.0.iter().map(|r| r[i]))
                );
                let view = tree.outcome();
                let mut expected = Decision {
                    action: view.played_action().unwrap(),
                    value: view.value().0,
                    counts: [0; 65],
                    policy: [0.; 65],
                    transitions: single.requests.len() as u32,
                    depth: single.depth,
                };
                for a in view.actions() {
                    expected.counts[a.action as usize] = a.visits;
                    expected.policy[a.action as usize] = a.improved;
                }
                assert_eq!(decision, &expected, "{name} root {i} at {budget}");
                assert_eq!(decision.value.to_bits(), expected.value.to_bits());
                assert_eq!(
                    decision.policy.map(f64::to_bits),
                    expected.policy.map(f64::to_bits)
                );
            }
        }
    }
    redraw::select(Method::Mean);
}

#[test]
fn cached_terminals_and_forced_pass_use_actual_work() {
    // Either corner leaves a forced pass before the last move.
    let opp = 2 | (1 << 62);
    let board = Othello {
        own: !(opp | 1 | (1 << 63)),
        opp,
        passes: 0,
        to_move: 0,
    };
    let mut forced = board;
    forced.play(0);
    let roots = [
        row(board),
        row(forced),
        row(Othello {
            to_move: 1,
            ..board
        }),
    ];
    let mut tape = Tape::default();
    let result = decide(&mut tape, &roots, &[0; 3], "T16", 32);
    assert_eq!(tape.0.len(), 6);
    assert!(tape.0.iter().all(|r| r.len() == 2));
    assert_eq!(
        tape.0
            .iter()
            .flatten()
            .copied()
            .filter(|&b| terminal(b))
            .count(),
        4
    );
    for i in [0, 2] {
        let d = &result[i];
        assert_eq!((d.transitions, d.depth), (6, 3));
        assert_eq!(d.counts[0] + d.counts[63], 32);
        assert_eq!(d.counts.iter().sum::<u32>(), 32);
        assert!(d.policy[1..63].iter().all(|&p| p == 0.));
        assert_eq!(d.policy[64], 0.);
    }
    assert!(result[0].value > 0.);
    assert_eq!(result[2].value, -result[0].value);
    let pass = &result[1];
    assert_eq!(pass.action, PASS);
    assert_eq!(pass.policy[64], 1.);
    assert_eq!(pass.counts, [0; 65]);
    assert_eq!((pass.transitions, pass.depth), (0, 0));
    assert_eq!(pass.value, roots[1].value);
    let mut no_work = Tape::default();
    let only = decide(&mut no_work, &roots[1..2], &[0], "T16", 32);
    assert_eq!(only, result[1..2]);
    assert!(no_work.0.is_empty());
}

#[test]
#[should_panic(expected = "prediction order changed")]
fn rejected_reply_from_another_root() {
    struct Reversed;
    impl Predict for Reversed {
        fn batch(&mut self, boards: &[Othello]) -> Vec<Leaf> {
            boards.iter().rev().copied().map(row).collect()
        }
    }
    let black = Othello::new();
    let mut white = black;
    white.play(19);
    decide(&mut Reversed, &[row(black), row(white)], &[1, 2], "M16", 32);
}
