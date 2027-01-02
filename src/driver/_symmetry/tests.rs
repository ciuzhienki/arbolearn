use super::*;
use crate::game::GeneralSum;
use crate::search::Proof;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Decide(bool),
    Chance,
    End,
}

impl Game for State {
    type Action = u8;
    type Utility = GeneralSum<2>;

    fn to_move(&self) -> u8 {
        1
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        if *self != Self::End {
            out.extend([3, 7]);
        }
    }
    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if *self == Self::Chance {
            out.extend([(7, f64::MAX), (3, f64::MAX / 2.)]);
            return true;
        }
        false
    }
    fn play(&mut self, _: u8) {
        *self = Self::End;
    }
    fn outcome(&self) -> Option<GeneralSum<2>> {
        (*self == Self::End).then_some(GeneralSum([3., -1.]))
    }
}

#[derive(Clone, Copy)]
enum View {
    Identity,
    Flip,
    Collapse,
}

impl Symmetry<State> for View {
    fn transform(&self, s: &State) -> State {
        match (self, *s) {
            (Self::Flip, State::Decide(b)) => State::Decide(!b),
            _ => *s,
        }
    }
    fn transform_action(&self, state: &State, a: u8) -> u8 {
        match (self, state) {
            (Self::Flip, State::Decide(_)) => 10 - a,
            (Self::Collapse, _) => 7,
            _ => a,
        }
    }
}

fn row() -> Row<State> {
    Evaluated {
        actions: vec![7, 3],
        priors: vec![2., 6.],
        value: GeneralSum([f64::MAX, 4.]),
    }
}

#[derive(Default)]
struct Model {
    calls: Vec<Vec<State>>,
    proofs: Vec<usize>,
}

impl Evaluator<State> for Model {
    fn evaluate(&mut self, batch: &[&State], out: &mut Vec<Row<State>>) {
        self.calls.push(batch.iter().map(|s| **s).collect());
        out.extend(batch.iter().map(|s| {
            if **s == State::Decide(true) {
                Evaluated {
                    actions: vec![3, 7],
                    priors: vec![1., 0.],
                    value: GeneralSum([f64::MAX, -2.]),
                }
            } else {
                row()
            }
        }));
    }
    fn take_proof(&mut self, index: usize) -> Option<Proof<u8>> {
        self.proofs.push(index);
        Some(Proof::decision(3, 1))
    }
}

#[test]
fn align_by_action_normalize_per_view_and_preserve_the_players() {
    let [a, b] = [State::Decide(false), State::Decide(true)];
    let mut evaluator = SymmetryEvaluator::new(Model::default(), [View::Identity, View::Flip]);
    let mut result = Vec::new();
    evaluator.evaluate(&[&a, &b], &mut result);
    assert_eq!(evaluator.evaluator.calls, [vec![a, b, b, a]]);
    assert_eq!(evaluator.evaluator.proofs, [0, 1, 2, 3]);
    assert!(evaluator.take_proof(0).is_none());
    assert_eq!(result.len(), 2);
    for (r, expected) in result.iter().zip([[0.375, 0.625], [0.625, 0.375]]) {
        assert_eq!(r.actions, [3, 7]);
        assert_eq!(r.priors, expected);
        assert_eq!(r.value, GeneralSum([f64::MAX, 1.]));
    }
}

#[test]
fn reordering_views_cannot_break_a_value_tie() {
    use View::{Flip, Identity};
    for views in [
        [Identity, Identity, Flip, Flip],
        [Identity, Flip, Identity, Flip],
        [Flip, Flip, Identity, Identity],
    ] {
        let out = evaluate_symmetries(&[&State::Decide(false)], &views, |batch| {
            Ok::<_, Error>(
                batch
                    .iter()
                    .map(|s| {
                        let sign = if **s == State::Decide(true) { -1. } else { 1. };
                        Evaluated {
                            value: GeneralSum([sign * f64::MAX, sign * 2_f64.powi(100)]),
                            ..row()
                        }
                    })
                    .collect(),
            )
        })
        .unwrap();
        assert_eq!(out[0].value, GeneralSum([0., 0.]));
        assert_eq!(out[0].priors, [0.5, 0.5]);
    }
}

#[test]
fn use_nature_and_payoffs_without_averaging_predicted_priors() {
    let mut evaluator = SymmetryEvaluator::new(Model::default(), [View::Identity, View::Flip]);
    assert!(evaluator.predict::<State>(&[]).unwrap().is_empty());
    assert!(evaluator.evaluator.calls.is_empty());
    let out = evaluator.predict(&[&State::Chance, &State::End]).unwrap();
    let chance = out.first().unwrap();
    assert_eq!(chance.actions, [7, 3]);
    assert_eq!(chance.priors, [2. / 3., 1. / 3.]);
    let end = out.last().unwrap();
    assert_eq!(end.value, GeneralSum([3., -1.]));
    assert!(end.actions.is_empty() && end.priors.is_empty());
}

#[test]
fn malformed_views_never_publish_partial_estimates() {
    let s = State::Decide(false);
    let run = |views: &[View], rows| -> Result<_, Error> {
        evaluate_symmetries(&[&s], views, |_| Ok(rows))
    };
    let single = &[View::Identity];
    assert_eq!(run(&[], vec![]), Err(Error::Dimensions));
    assert_eq!(run(&[View::Collapse], vec![row()]), Err(Error::Dimensions));
    assert_eq!(run(single, vec![]), Err(Error::Dimensions));
    let bad = |r| run(&[View::Identity, View::Flip], vec![row(), r]);
    assert_eq!(
        bad(Evaluated {
            actions: vec![3, 3],
            ..row()
        }),
        Err(Error::Dimensions)
    );
    assert_eq!(
        bad(Evaluated {
            priors: vec![1.],
            ..row()
        }),
        Err(Error::Dimensions)
    );
    for p in [-1., f32::INFINITY, f32::NAN] {
        assert_eq!(
            bad(Evaluated {
                priors: vec![1., p],
                ..row()
            }),
            Err(Error::InvalidRule)
        );
    }
    assert_eq!(
        bad(Evaluated {
            value: GeneralSum([0., f64::NAN]),
            ..row()
        }),
        Err(Error::NonFinite)
    );
    let uniform = Evaluated {
        priors: vec![0.; 2],
        ..row()
    };
    assert_eq!(
        run(single, vec![uniform]).unwrap().first().unwrap().priors,
        [0.5, 0.5]
    );
}
