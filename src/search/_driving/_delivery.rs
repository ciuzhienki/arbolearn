//! Check the driver's accepted prefix and the order in which it counts a group of replies.

use super::*;
use crate::_testing::{
    dice::Dice,
    paid::PaidZeroSum,
    shuttle::{Repetition, Shuttle},
};
use crate::driver::{lockstep_bounded, single};
use crate::search::_experiments::Probe;
use std::hash::Hash;

fn paired<G: Game<Utility = ZeroSum> + Hash>(root: G) {
    let mut searches: Vec<_> = (0..4)
        .map(|seed| {
            let mut search = Search::new(
                root.clone(),
                Config {
                    seed,
                    variance: seed % 2 == 0,
                    afterstates: seed >= 2,
                    ..Config::default()
                },
            );
            search
                .begin(Spec {
                    root: if seed == 2 {
                        RootPolicy::Interior
                    } else {
                        RootPolicy::Halving { candidates: 6 }
                    },
                    ..Spec::halving(199 + 80 * seed as u32)
                })
                .unwrap();
            search
        })
        .collect();
    let mut reference = searches.clone();
    for s in &mut reference {
        s.probe = Probe::Packet;
        // Individual delivery in the order used by the driver.
        let mut requests = Vec::new();
        for _ in 0..1000 {
            let report = s.step(s.packet_limit().min(12), &mut requests);
            for row in requests.drain(..) {
                let mut out = Vec::new();
                Hashed.evaluate(&[&row.state], &mut out);
                s.resolve(row.token, out[0].as_evaluation()).unwrap();
            }
            if matches!(report.status, Status::Finished(_)) {
                break;
            }
        }
        assert!(s.outcome().stop_reason().is_some());
    }
    for limit in [1, 3, 10, 21, usize::MAX] {
        let mut bounded = searches.clone();
        lockstep_bounded(&mut bounded, &mut Hashed, 12, limit, || false).unwrap();
        for (a, b) in bounded.iter().zip(&reference) {
            assert!(a.drained());
            assert_eq!(a.noise, b.noise);
            assert_eq!(a.store.stats.q, b.store.stats.q);
            assert_eq!(a.store.stats.visits, b.store.stats.visits);
            assert_eq!(
                a.outcome().training_targets(),
                b.outcome().training_targets()
            );
            assert_eq!(a.outcome().spread(0), b.outcome().spread(0));
            assert_eq!(a.outcome().actions(), b.outcome().actions());
        }
    }
    // The single driver fills a partially placed packet before evaluating. Compare both delivery modes with that same scheduling rule.
    for a in &mut searches {
        let mut b = a.clone();
        b.probe = Probe::Packet;
        single(a, &mut Hashed, 12, || false).unwrap();
        single(&mut b, &mut Hashed, 12, || false).unwrap();
        assert_eq!(a.noise, b.noise);
        assert_eq!(a.store.stats.q, b.store.stats.q);
        assert_eq!(a.outcome().actions(), b.outcome().actions());
        assert_eq!(
            a.outcome().training_targets(),
            b.outcome().training_targets()
        );
    }
}

#[test]
fn driver_matches_individual_replies_even_when_a_group_straddles_device_batches() {
    paired(Othello::new());
    paired(Dice::new(5));
    paired(Shuttle::new(Repetition::Threefold));
    paired(PaidZeroSum::new(271, 6, 5, true));
}

struct Invalid;

impl Evaluator<Othello> for Invalid {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        Uniform.evaluate(batch, out);
        if batch.len() > 1 {
            out[0].value = ZeroSum(1.0);
            out[1].value = ZeroSum(f64::INFINITY);
        }
    }
}

#[test]
fn an_invalid_second_reply_preserves_the_first_value_and_its_visit() {
    let mut search = Search::new(Othello::new(), Config::default());
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(128)
        })
        .unwrap();
    assert_eq!(
        single(&mut search, &mut Invalid, 4, || false),
        Err(Error::NonFiniteValue)
    );
    assert_eq!(search.pending_requests(), 3);
    assert_eq!(search.outcome().value(), ZeroSum(0.5));
    search.cancel();
    assert_eq!(search.outcome().visits(), (1, 1));
    assert_eq!(
        search
            .outcome()
            .actions()
            .iter()
            .filter_map(|a| a.value)
            .collect::<Vec<_>>(),
        [ZeroSum(1.0)]
    );
    crate::search::_graph::assert_drained_graph(&search);
}
