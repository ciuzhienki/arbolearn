//! Count copies at the model boundary independently of batch size.

use super::*;
use crate::game::{Game, Step as Move};
use crate::rl::planning::{
    Enumerated, GameModel, Leaf, LeafProposal, PotentialModel, PriorScope, ScoreUse, Scored,
    Uniform,
};
use std::cell::Cell;

#[derive(Debug, PartialEq)]
struct State<'a> {
    id: u8,
    copies: &'a Cell<usize>,
}

impl Clone for State<'_> {
    fn clone(&self) -> Self {
        self.copies.set(self.copies.get() + 1);
        Self {
            id: self.id,
            copies: self.copies,
        }
    }
}

impl Game for State<'_> {
    type Action = u8;
    type Utility = f64;
    const REWARDS: bool = true;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.outcome().is_none() {
            out.extend([1, 2, 5]);
        }
    }

    fn play(&mut self, action: u8) {
        self.id += action;
    }

    // This game has no path exclusions. The default check copies the
    // state, which is independent of copying a model input.
    fn check_play(&self, _: u8) -> Move<f64> {
        Move::Legal
    }

    fn outcome(&self) -> Option<f64> {
        (self.id % 10 == 2).then_some(0.)
    }

    fn reward(&self, action: u8) -> (f64, f64) {
        (f64::from(action), 0.5)
    }
}

fn step<'a>(state: &State<'a>, action: u8) -> Result<Step<Discrete<State<'a>, u8>>, ()> {
    let next = State {
        id: state.id + action,
        copies: state.copies,
    };
    let mut actions = Vec::new();
    next.legal_actions(&mut actions);
    let obs = Discrete::new(next, actions);
    let reward = f64::from(action);
    Ok(if obs.state.outcome().is_some() {
        Step::terminal(obs, reward)
    } else {
        Step::new(obs, reward)
    })
}

fn score(batch: &mut [Leaf<'_, State<'_>, u8>]) -> Result<(), ()> {
    for leaf in batch {
        leaf.priors.fill(1.);
        leaf.value = Some(f64::from(leaf.observation.state.id));
    }
    Ok(())
}

fn potential(state: &State<'_>) -> f64 {
    f64::from(state.id) * 0.25
}

fn compare_inputs<'a>(
    model: &mut impl Evaluator<State<'a>, u8, f64>,
    a: &State<'a>,
    b: &State<'a>,
) {
    let inputs = [(a, 5), (b, 2), (b, 1), (a, 2)];
    let owned = inputs.map(|(parent, action)| Input {
        parent: parent.clone(),
        action,
    });
    let borrowed = inputs.map(|(parent, action)| Input { parent, action });
    let (mut expected, mut actual) = (Vec::new(), Vec::new());
    model.evaluate(&owned.each_ref(), &mut expected);
    model.evaluate_borrowed(&borrowed, &mut actual);
    assert_eq!(expected.len(), inputs.len());
    assert_eq!(actual, expected);
}

#[test]
fn rules_and_enumeration_keep_their_parents_borrowed_through_scoring_and_shaping() {
    let copies = Cell::new(0);
    let state = |id| State {
        id,
        copies: &copies,
    };
    let a = Discrete::new(state(10), [5, 2, 1]);
    let b = Discrete::new(state(30), [2, 1]);
    let observations = [&a, &b, &a];
    let mut scored =
        Scored::new::<State<'_>, u8, f64>(GameModel::new(Uniform), score, ScoreUse::Both);
    scored.scope = PriorScope::Interior;
    let mut rules = PotentialModel::new::<State<'_>, u8, f64>(scored, potential);
    let mut proposals = Enumerated::new::<State<'_>, u8>(step, LeafProposal::new(score));
    proposals.gamma = 0.5;
    let mut enumerated = PotentialModel::new::<State<'_>, u8, f64>(proposals, potential);
    compare_inputs(&mut rules, &a.state, &b.state);
    compare_inputs(&mut enumerated, &a.state, &b.state);
    for limit in [1, 2, 5, 8, 32] {
        copies.set(0);
        let from_rules = OneStep::new(&mut rules)
            .with_batch_limit(limit)
            .values(&observations)
            .unwrap();
        // Eight mutable games to play, five live decisions to score.
        assert_eq!(copies.get(), observations.len() + 8 + 5);
        copies.set(0);
        let from_proposals = OneStep::new(&mut enumerated)
            .with_batch_limit(limit)
            .values(&observations)
            .unwrap();
        assert_eq!(copies.get(), observations.len());
        assert_eq!(from_rules, from_proposals);
        assert_eq!(from_rules[0].values, [(5, 10.), (2, -0.5), (1, 4.)]);
        assert_eq!(from_rules[1].values, [(2, -5.5), (1, 9.)]);
        assert_eq!(from_rules[2], from_rules[0]);
    }
}
