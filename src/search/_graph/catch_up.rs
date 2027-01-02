//! Shared child visits across packets and per-edge limits.

use super::*;

#[test]
fn a_shared_node_reached_twice_in_a_packet_does_not_catch_up_its_first_visits() {
    for k in 1..=8 {
        let mut search = Search::new(Diamond(0), Config::default());
        search
            .begin(Spec {
                root: RootPolicy::Interior,
                ..Spec::halving(40)
            })
            .unwrap();
        run(&mut search, 1, &mut Uniform);
        // After a reset every evaluated node is unvisited, so packets meet first visits below the shared node.
        search
            .begin(Spec {
                root: RootPolicy::Interior,
                ..Spec::halving(40)
            })
            .unwrap();
        run(&mut search, k, &mut Uniform);
        assert_drained_graph(&search);
    }
}

#[test]
fn a_cap_on_shared_credit_preserves_the_cache_but_spends_more_visits_below_it() {
    fn below(limit: Option<u32>, packet: u32) -> u64 {
        let mut search = Search::new(
            Diamond(0),
            Config {
                catch_up_limit: limit,
                ..Config::default()
            },
        );
        let mut evaluator = Counting {
            inner: Uniform,
            calls: 0,
        };
        for statistics in [Statistics::Reset, Statistics::Keep, Statistics::Reset] {
            let first = evaluator.calls;
            search
                .begin(Spec {
                    root: RootPolicy::Interior,
                    statistics,
                    ..Spec::halving(40)
                })
                .unwrap();
            run(&mut search, packet, &mut evaluator);
            assert_drained_graph(&search);
            assert_eq!(evaluator.calls, 6);
            if first > 0 {
                assert_eq!(evaluator.calls, first)
            }
            assert_eq!(search.outcome().node_count(), 7);
        }
        let root = search.outcome().root_node();
        let center = |a| {
            root.edge(a)
                .unwrap()
                .child
                .unwrap()
                .edge(0)
                .unwrap()
                .child
                .unwrap()
        };
        assert_eq!(center(0).id(), center(1).id());
        center(0).visits()
    }
    for packet in [1, 2, 4, 8] {
        // 40 visits pass the root. Two settle the immediate children
        // and one supplies the shared center's own evaluation.
        let zero = below(Some(0), packet);
        assert_eq!(zero, 37);
        let limited = below(Some(4), packet);
        let all = below(None, packet);
        assert!(limited >= zero - 8 && limited <= zero);
        assert!(
            all < limited,
            "packet={packet} full={all} limited={limited}"
        );
        assert_eq!(below(Some(u32::MAX), packet), all);
    }
}
