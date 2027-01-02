//! Validation and overflow checks for exploration parameters.

use super::*;

#[test]
fn invalid_exploration_cannot_reach_the_packet_allocator() {
    for c in [-1.0, f64::NAN, f64::INFINITY] {
        for interior in [
            Interior::Puct {
                c,
                fpu: FPU,
                loss: None,
            },
            Interior::Uct { c },
        ] {
            let config = Config {
                interior,
                ..Config::default()
            };
            let mut search = Search::new(Othello::new(), config);
            assert_eq!(
                search.begin(Spec::halving(10)),
                Err(Error::InvalidExploration)
            );
        }
    }
}

#[test]
fn active_confidence_and_gumbel_parameters_must_be_finite() {
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (level, share) in [(x, 0.5), (1., x)] {
            let config = Config {
                interior: Interior::Uct { c: C },
                lower_bound: Some(LowerBound { level, share }),
                ..Config::default()
            };
            let mut search = Search::new(Othello::new(), config);
            assert_eq!(
                search.begin(Spec::halving(8)),
                Err(Error::InvalidExploration)
            );
        }
        for (c_visit, c_scale) in [(x, 0.1), (50., x)] {
            let mut config = Config {
                sigma: crate::alloc::Sigma { c_visit, c_scale },
                ..Config::default()
            };
            // Standardization does not read sigma.
            Search::new(Othello::new(), config)
                .begin(Spec::halving(8))
                .unwrap();
            config.transform = Transform::Gumbel;
            let mut search = Search::new(Othello::new(), config);
            assert_eq!(
                search.begin(Spec::halving(8)),
                Err(Error::InvalidExploration)
            );
        }
    }
}

#[test]
fn gumbel_requires_a_finite_factor_even_after_tree_reuse() {
    let config = |c_visit, c_scale| Config {
        transform: Transform::Gumbel,
        sigma: crate::alloc::Sigma { c_visit, c_scale },
        ..Config::default()
    };
    // Finite coefficients can overflow at zero or after enough visits.
    for config in [config(2., f64::MAX), config(0., f64::MAX / 2.)] {
        assert_eq!(
            Search::new(Othello::new(), config).begin(Spec::halving(3)),
            Err(Error::InvalidExploration)
        );
    }
    let finite = f64::MAX / u64::MAX as f64;
    Search::new(Othello::new(), config(0., finite))
        .begin(Spec::halving(3))
        .unwrap();
}

#[test]
fn nonfinite_puct_reductions_and_virtual_losses_are_rejected() {
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (fpu, loss) in [(invalid, None), (FPU, Some(invalid))] {
            let config = Config {
                interior: Interior::Puct { c: C, fpu, loss },
                ..Config::default()
            };
            let mut search = Search::new(Othello::new(), config);
            assert_eq!(
                search.begin(Spec::halving(10)),
                Err(Error::InvalidExploration)
            );
        }
    }
}

#[test]
fn finite_exploration_must_not_turn_every_score_into_infinity() {
    for interior in [
        Interior::Uct { c: f64::MAX },
        Interior::Puct {
            c: f64::MAX,
            fpu: FPU,
            loss: None,
        },
    ] {
        let mut search = Search::new(
            Othello::new(),
            Config {
                interior,
                ..Config::default()
            },
        );
        search
            .begin(Spec {
                root: RootPolicy::Interior,
                ..Spec::halving(4)
            })
            .unwrap();
        run(&mut search, 1, &mut crate::_testing::Uniform);
        let counts: Vec<_> = search.outcome().visit_counts().map(|(_, n, _)| n).collect();
        assert_eq!(counts, [1; 4], "{interior:?}");
    }
}
