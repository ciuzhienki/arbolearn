//! Checks of discrete progressive widening on a two-ply tree.

use crate::_testing::{Bounded, Uniform};
use crate::game::ZeroSum;
use crate::search::_tests::run;
use crate::search::*;

/// Both root moves offer the same set of replies. Only the last reply wins.
#[derive(Clone, Copy)]
struct Wide {
    ply: u8,
    last: u16,
}

impl Game for Wide {
    type Action = u16;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        self.ply % 2
    }

    fn legal_actions(&self, out: &mut Vec<u16>) {
        match self.ply {
            0 => out.extend([0, 1]),
            1 => out.extend(0..=self.last),
            _ => {}
        }
    }

    fn play(&mut self, action: u16) {
        if self.ply == 1 {
            self.last = u16::from(action == self.last);
        }
        self.ply += 1;
    }

    fn outcome(&self) -> Option<ZeroSum> {
        (self.ply == 2).then(|| ZeroSum(-f64::from(self.last)))
    }
}

fn one_candidate(budget: u32) -> Spec<u16> {
    Spec {
        root: RootPolicy::Halving { candidates: 1 },
        noise: Noise::Zero,
        ..Spec::halving(budget)
    }
}

#[test]
fn widening_limits_interior_allocation_and_resets_without_losing_the_cached_edges() {
    for interior in [
        Interior::Tracking,
        Interior::Regularized,
        Interior::Uct { c: 1.0 },
        Interior::Puct {
            c: 1.25,
            fpu: 0.0,
            loss: None,
        },
    ] {
        let config = Config {
            interior,
            progressive_widening: true,
            ..Config::default()
        };
        let mut s = Search::new(Wide { ply: 0, last: 4095 }, config);
        for (statistics, budget, width) in [
            (Statistics::Reset, 2, 1),
            (Statistics::Keep, 3, 2),
            (Statistics::Extend, 6, 3),
            (Statistics::Extend, 66, 9),
            (Statistics::Reset, 2, 1),
        ] {
            s.begin(Spec {
                statistics,
                ..one_candidate(budget)
            })
            .unwrap();
            run(&mut s, 1, &mut Uniform);
            assert_eq!(s.outcome().stop_reason(), Some(StopReason::Budget));
            let child = s.child_of(s.root, 0);
            let stats = &s.store.stats;
            let active: Vec<_> = s
                .store
                .touched(child)
                .filter(|&i| stats.visits[i] > 0)
                .map(|i| stats.edge[i])
                .collect();
            assert_eq!(active, (0..width).collect::<Vec<_>>(), "{interior:?}");
        }
        s.advance(0).unwrap();
        s.begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(16)
        })
        .unwrap();
        run(&mut s, 16, &mut Uniform);
        assert_eq!(
            s.outcome()
                .visit_counts()
                .filter(|&(_, n, _)| n > 0)
                .count(),
            16
        );
    }
}

#[test]
fn widening_uses_fewer_reply_nodes_for_the_same_number_of_visits() {
    for (progressive_widening, replies) in [(false, 1024), (true, 32)] {
        let mut s = Search::new(
            Wide { ply: 0, last: 4095 },
            Config {
                interior: Interior::Uct { c: 2.0 },
                progressive_widening,
                ..Config::default()
            },
        );
        // One visit evaluates the child. The last of the next 1024 sees 1023 completed replies.
        s.begin(one_candidate(1025)).unwrap();
        run(&mut s, 1, &mut Uniform);
        let child = s.child_of(s.root, 0);
        assert_eq!(s.store.touched(child).len(), replies);
        assert_eq!(s.outcome().node_count(), 2 + replies);
        assert_eq!(s.outcome().visits(), (1025, 1025));
        assert_eq!(s.outcome().value(), ZeroSum(0.0));
    }
}

#[test]
fn tracking_normalizes_the_admitted_priors_and_ignores_the_tail() {
    let mut s = Search::new(
        Wide { ply: 0, last: 4095 },
        Config {
            progressive_widening: true,
            ..Config::default()
        },
    );
    s.begin(one_candidate(8)).unwrap();
    let mut requests = Vec::new();
    for _ in 0..2 {
        s.step(1, &mut requests);
        let request = requests.pop().unwrap();
        let actions = crate::_testing::legal(&request.state);
        let mut priors = vec![1.0; actions.len()];
        // Put two draws ahead of the winning reply so both completed values are zero.
        if actions.len() > 2 {
            priors[123] = 5.0;
            priors[42] = 2.0;
        }
        s.resolve(
            request.token,
            Evaluation {
                value: ZeroSum(0.0),
                actions: &actions,
                priors: &priors,
            },
        )
        .unwrap();
    }
    // A packet of six admits six edges, with priors 5, 2, 1, 1, 1, 1. Of seven visits in total the first two take three and one, and three tied edges get the remainder.
    assert_eq!(s.step(1, &mut requests).placed, 1);
    assert_eq!(s.step(6, &mut requests).placed, 6);
    let child = s.child_of(s.root, 0);
    let visits: Vec<_> = s
        .store
        .touched(child)
        .map(|i| {
            let action = s.store.action(child, s.store.stats.edge[i]).unwrap();
            (action, s.store.stats.visits[i])
        })
        .collect();
    assert_eq!(visits, [(123, 3), (42, 1), (0, 1), (1, 1), (2, 1)]);
}

#[test]
fn a_prefix_of_exact_draws_cannot_hide_a_winning_reply_from_the_solver() {
    let mut s = Search::new(
        Bounded(Wide { ply: 0, last: 7 }),
        Config {
            progressive_widening: true,
            ..Config::default()
        },
    );
    s.begin(one_candidate(3)).unwrap();
    run(&mut s, 1, &mut Uniform);
    let child = s.child_of(s.root, 0);
    assert!(!s.store.exact(child));
    s.begin(Spec {
        statistics: Statistics::Keep,
        ..one_candidate(10)
    })
    .unwrap();
    run(&mut s, 1, &mut Uniform);
    assert!(s.store.exact(child));
    assert_eq!(s.store.value(child), ZeroSum(-1.0));
}
