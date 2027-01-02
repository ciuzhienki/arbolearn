//! What a root can infer from one visit to each outcome of nature.

use crate::search::*;

#[derive(Clone, Copy)]
enum Trial {
    Start,
    Coin,
    Live(f64),
    Paid(f64),
}

impl Game for Trial {
    type Action = u8;
    type Utility = f64;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        match self {
            Self::Start | Self::Coin => out.extend([0, 1]),
            Self::Live(_) => out.push(0),
            Self::Paid(_) => (),
        }
    }

    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if matches!(self, Self::Coin) {
            out.extend([(0, 0.5), (1, 0.5)]);
            true
        } else {
            false
        }
    }

    fn play(&mut self, action: u8) {
        *self = match *self {
            Self::Start if action == 0 => Self::Coin,
            Self::Start => Self::Paid(-1.),
            Self::Coin if action == 0 => Self::Live(0.25),
            Self::Coin => Self::Live(0.75),
            Self::Live(v) => Self::Paid(1. - v),
            Self::Paid(_) => return,
        };
    }

    fn outcome(&self) -> Option<f64> {
        if let Self::Paid(x) = self {
            Some(*x)
        } else {
            None
        }
    }
}

fn search(start: Trial, budget: u32) -> Search<Trial> {
    let mut search = Search::new(
        start,
        Config {
            interior: Interior::Uct { c: 10. },
            lower_bound: Some(LowerBound::default()),
            afterstates: false,
            ..Config::default()
        },
    );
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            ..Spec::halving(budget)
        })
        .unwrap();
    let mut requests = Vec::new();
    while search.outcome().stop_reason().is_none() {
        search.step(1, &mut requests);
        for req in requests.drain(..) {
            let value = if let Trial::Live(x) = req.state {
                x
            } else {
                0.
            };
            let mut actions = Vec::new();
            req.state.legal_actions(&mut actions);
            search
                .resolve(
                    req.token,
                    Evaluation {
                        value,
                        actions: &actions,
                        priors: &vec![1.; actions.len()],
                    },
                )
                .unwrap();
        }
    }
    search
}

#[test]
fn nature_does_not_supply_within_outcome_replicates() {
    let two = search(Trial::Coin, 2).outcome().spread(0).unwrap();
    assert_eq!((two.noise, two.luck), (0., 0.0625));
    assert_eq!(two.error, None);
    let three = search(Trial::Coin, 3).outcome().spread(0).unwrap();
    assert_eq!(three.error, None);
    let four = search(Trial::Coin, 4).outcome().spread(0).unwrap();
    // Both conditional means have SE 0.25, with equal probability.
    let expected = 0.25 / 2_f64.sqrt();
    assert!((four.error.unwrap() - expected).abs() < 1e-14);
}

#[test]
fn a_leader_without_an_error_estimate_keeps_its_place() {
    for n in [2, 3, 4] {
        let tree = search(Trial::Start, n);
        let result = tree.outcome();
        let actions = result.actions();
        let coin = actions.iter().find(|a| a.action == 0).unwrap();
        let loss = actions.iter().find(|a| a.action == 1).unwrap();
        assert!(coin.visits >= loss.visits && loss.visits > 0);
        assert_eq!(loss.spread.unwrap().error, Some(0.));
        assert_eq!(coin.spread.unwrap().error, None);
        assert_eq!(result.played_action(), Some(0), "budget {n}");
    }
}
