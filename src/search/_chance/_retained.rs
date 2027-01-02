//! A reset keeps exact outcomes while clearing their visits.

use crate::_testing::{Bounded, Uniform};
use crate::game::{Game, ZeroSum};
use crate::root::{ChanceBackup, Error, Rule};
use crate::search::{_tests::run, Config, Noise, RootPolicy, Search, Spec, Statistics};
use std::num::NonZeroU32;

#[derive(Clone)]
enum Lottery {
    Root,
    Draw,
    Prize,
    Open,
    End,
}

impl Game for Lottery {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, actions: &mut Vec<u8>) {
        match self {
            Self::Root => actions.push(0),
            Self::Open => actions.extend([0, 1]),
            _ => {}
        }
    }

    fn play(&mut self, action: u8) {
        *self = match (&*self, action) {
            (Self::Root, 0) => Self::Draw,
            (Self::Draw, 0) => Self::Prize,
            (Self::Draw, 1) => Self::Open,
            (Self::Open, _) => Self::End,
            _ => panic!("invalid action"),
        };
    }

    fn outcome(&self) -> Option<ZeroSum> {
        match self {
            Self::Prize => Some(ZeroSum(1.)),
            Self::End => Some(ZeroSum(-1.)),
            _ => None,
        }
    }

    fn chance_outcomes(&self, outcomes: &mut Vec<(u8, f64)>) -> bool {
        if matches!(self, Self::Draw) {
            outcomes.extend([(0, 0.625), (1, 0.375)]);
            true
        } else {
            false
        }
    }
}

#[test]
fn a_proven_outcome_keeps_its_mass_after_reset() {
    for afterstates in [false, true] {
        let mut tree = Search::new(
            Bounded(Lottery::Root),
            Config {
                afterstates,
                search_single_action: true,
                ..Config::default()
            },
        );
        let spec = Spec {
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            statistics: Statistics::Reset,
            ..Spec::halving(1 + u32::from(afterstates))
        };
        for _ in 0..2 {
            tree.begin(spec.clone()).unwrap();
            run(&mut tree, 1, &mut Uniform);
        }
        let out = tree.outcome();
        let action = out.root_node().edge(0).unwrap();
        let chance = action.child.unwrap();
        let prize = chance.edge(0).unwrap();
        assert_eq!(prize.visits, 0);
        assert!(prize.proof().is_some());
        assert_eq!(prize.value(), Some(ZeroSum(1.)));
        assert!(prize.backup().is_none());
        assert_eq!(chance.edge(1).unwrap().visits, 1);
        assert_eq!(
            action.value(),
            Some(ZeroSum(if afterstates { 0.3125 } else { 0.625 }))
        );
        let rules =
            [ChanceBackup::Observed, ChanceBackup::Predicted].map(|r| Rule::Visits.with_chance(r));
        let both = out.revalue_many(rules).unwrap();
        if !afterstates {
            // The proof contributes to a policy read even though the
            // original transition is missing from the replay evidence.
            let short = rules.map(|r| r.with_horizon(NonZeroU32::MIN));
            assert_eq!(out.revalue_many(short).unwrap(), both);
            assert_eq!(out.replay_horizon(NonZeroU32::MIN), Err(Error::NoDecision));
        }
        for (i, rule) in rules.into_iter().enumerate() {
            let actions = out.revalue(rule).unwrap();
            assert_eq!(actions[0].value, ZeroSum(0.625));
            assert_eq!(both[0].values[i], actions[0].value);
        }
    }
}

#[test]
fn missing_afterstate_at_the_limit_uses_covered_probability() {
    let mut tree = Search::new(
        Bounded(Lottery::Root),
        Config {
            afterstates: false,
            search_single_action: true,
            ..Config::default()
        },
    );
    tree.begin(Spec {
        root: RootPolicy::Interior,
        noise: Noise::Zero,
        ..Spec::halving(1)
    })
    .unwrap();
    run(&mut tree, 1, &mut Uniform);
    let out = tree.outcome();
    let complete = Rule::Visits.with_chance(ChanceBackup::Predicted);
    let observed = Rule::Visits.with_chance(ChanceBackup::Observed);
    let short = complete.with_horizon(NonZeroU32::MIN);
    // One sampled prize and one missing outcome. Prediction-based
    // completion remains an error strictly above the read boundary.
    assert_eq!(out.revalue(complete), Err(Error::NoDecision));
    assert_eq!(
        out.revalue(complete.with_horizon(NonZeroU32::new(2).unwrap())),
        Err(Error::NoDecision)
    );
    let expected = out.revalue(observed).unwrap();
    assert_eq!(expected[0].value, ZeroSum(1.));
    assert_eq!(out.revalue(short).unwrap(), expected);
    let both = out.revalue_many([short, observed]).unwrap();
    assert_eq!(both[0].values, [expected[0].value; 2]);
}
