//! Chance-node bounds and expectimax checks on `EinStein würfelt nicht!` ([`crate::_testing::ewn`]).

use std::collections::HashMap;

use crate::_testing::Uniform;
use crate::_testing::ewn::{DEAD, Ewn};
use crate::game::{Game, ZeroSum};
use crate::search::_reward_tests::assert_values_bounded;
use crate::search::_tests::run;
use crate::search::*;

#[test]
fn ewn_bounds_contain_expectimax_with_and_without_afterstates() {
    let mut memo = HashMap::new();
    // A 3 by 3 endgame where player 0 rolled a dead cube (1), forcing a choice between cubes 0 and 2.
    let mut pos = [[DEAD; 6]; 2];
    pos[0][0] = 4;
    pos[0][2] = 5;
    pos[1][0] = 1;
    pos[1][1] = 3;
    let roots = [
        ("2x2-start", Ewn::new(2, 2), 2048),
        (
            "2x2-dec",
            {
                let mut g = Ewn::new(2, 2);
                g.play(0);
                g
            },
            2048,
        ),
        ("3x3-dead-die", Ewn::from_pos(3, 3, pos, 0, Some(1)), 4096),
    ];
    for (name, root, budget) in roots {
        let exact = root.expectimax(&mut memo);
        for afterstates in [false, true] {
            for k in [1, 4] {
                let mut search = Search::new(
                    root,
                    Config {
                        afterstates,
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
                run(&mut search, k, &mut Uniform);
                let label = format!("{name}, afterstates {afterstates}, k {k}");
                assert_values_bounded(&search, |s| ZeroSum(s.expectimax(&mut memo)), &label);
                if search.store.exact(search.root) {
                    let got = search.store.value(search.root).0;
                    assert!((got - exact).abs() < 1e-9, "{label}: {got} != {exact}");
                }
            }
        }
    }
    // The 2 by 2 opening (a chance root) solves to its exact expectimax value.
    let start = Ewn::new(2, 2);
    let mut search = Search::new(start, Config::default());
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            ..Spec::halving(4096)
        })
        .unwrap();
    run(&mut search, 1, &mut Uniform);
    assert_eq!(search.outcome().stop_reason(), Some(StopReason::Solved));
    assert!((search.outcome().value().0 - start.expectimax(&mut memo)).abs() < 1e-9);
}
