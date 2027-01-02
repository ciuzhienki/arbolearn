//! Early stopping and proof-based pruning on bandit problems.

use super::*;

#[test]
fn halving_certificates_match_full_search() {
    use crate::search::{Statistics, StopReason};

    let mut cases = 0;
    let mut saved = 0;
    let mut total = 0;
    let mut stopped = 0;
    for width in [2, 3, 6, 9] {
        let actions: Vec<_> = (0..width).collect();
        for seed in 0..12 {
            let mut rng = crate::rng::Rng::new(seed);
            let means: Vec<_> = actions
                .iter()
                .map(|_| match seed % 3 {
                    0 => 0.5,
                    1 => (rng.next_u64() % 3) as f64 - 1.,
                    _ => rng.open01(),
                })
                .collect();
            let priors: Vec<_> = actions
                .iter()
                .map(|&a| match seed % 4 {
                    0 => 1.,
                    1 => {
                        if a == 0 {
                            1.
                        } else {
                            0.
                        }
                    }
                    _ => (-12. * rng.open01()).exp() as f32,
                })
                .collect();
            for transform in [Transform::Standardized, Transform::Gumbel] {
                for budget in [1, 2, 5, 12, 31, 64, 127] {
                    for packet in [1, 4, 13] {
                        let play = |stop_when_decided| {
                            let mut s = Search::new(
                                Bandit {
                                    means: &means,
                                    arm: None,
                                    exact: true,
                                },
                                Config {
                                    seed,
                                    transform,
                                    stop_when_decided,
                                    ..Config::default()
                                },
                            );
                            let mut run = |spec, stop| {
                                s.config.stop_when_decided = stop;
                                s.begin(spec).unwrap();
                                let mut requests = Vec::new();
                                while !matches!(
                                    s.step(packet, &mut requests).status,
                                    Status::Finished(_)
                                ) {
                                    for r in requests.drain(..) {
                                        s.resolve(
                                            r.token,
                                            Evaluation {
                                                actions: &actions,
                                                priors: &priors,
                                                value: ZeroSum(0.),
                                            },
                                        )
                                        .unwrap();
                                    }
                                }
                            };
                            let reuse = seed % 3 == 2;
                            if reuse {
                                run(Spec::halving(7), false);
                            }
                            run(
                                Spec {
                                    statistics: if reuse {
                                        Statistics::Keep
                                    } else {
                                        Statistics::Reset
                                    },
                                    noise: if seed % 2 == 0 {
                                        Noise::Drawn
                                    } else {
                                        Noise::Zero
                                    },
                                    exclude: if width > 2 && seed >= 6 {
                                        vec![1]
                                    } else {
                                        vec![]
                                    },
                                    ..Spec::halving(budget)
                                },
                                stop_when_decided,
                            );
                            (
                                s.outcome().played_action().unwrap(),
                                s.total_new,
                                s.finished,
                            )
                        };
                        let full = play(false);
                        let early = play(true);
                        assert_eq!(
                            early.0, full.0,
                            "{width} {seed} {budget} {packet} {transform:?}"
                        );
                        assert_eq!(full.1, u64::from(budget));
                        if early.1 < full.1 {
                            assert_eq!(early.2, Some(StopReason::Decided));
                            stopped += 1;
                        }
                        saved += full.1 - early.1;
                        total += full.1;
                        cases += 1;
                    }
                }
            }
        }
    }
    println!("{stopped}/{cases} early, {saved}/{total} visits saved");
    assert!(stopped > 0 && saved > 0);
}

/// The initial shortlist can consist entirely of losses. Even when no alternative has a positive prior, a proof must take precedence.
#[test]
fn halving_rejects_refuted_candidates_before_the_root_is_solved() {
    use crate::_testing::{Bounded, Uniform};
    use crate::search::{_tests::run, Statistics, StopReason};

    let values = [-1., -1., 0., 1., -1.];
    for transform in [Transform::Gumbel, Transform::Standardized] {
        for packet in [1, 4] {
            for candidates in [1, 2] {
                let mut s = Search::new(
                    Bounded(Bandit {
                        means: &values,
                        arm: None,
                        exact: true,
                    }),
                    Config {
                        transform,
                        ..Config::default()
                    },
                );
                let spec = |budget, statistics| Spec {
                    noise: Noise::Zero,
                    root: RootPolicy::Halving { candidates },
                    exclude: vec![4],
                    statistics,
                    ..Spec::halving(budget)
                };
                s.begin(spec(candidates, Statistics::Reset)).unwrap();
                let mut requests = Vec::new();
                s.step(1, &mut requests);
                s.resolve(
                    requests.pop().unwrap().token,
                    Evaluation {
                        value: ZeroSum(0.),
                        actions: &[0, 1, 2, 3, 4],
                        priors: &[2., 1., 0., 0., 4.],
                    },
                )
                .unwrap();
                run(&mut s, packet, &mut Uniform);
                assert_eq!(s.outcome().stop_reason(), Some(StopReason::Budget));
                let chosen = s.outcome().played_action().unwrap();
                assert!(chosen >= candidates as usize && chosen < 4, "{chosen}");
                for statistics in [Statistics::Keep, Statistics::Reset] {
                    s.begin(spec(16, statistics)).unwrap();
                    run(&mut s, packet, &mut Uniform);
                    assert_eq!(s.outcome().stop_reason(), Some(StopReason::Solved));
                    assert_eq!(s.outcome().played_action(), Some(3));
                    assert!(s.outcome().actions().iter().all(|a| {
                        (a.action >= candidates as usize && a.action < 4) || a.new_visits == 0
                    }));
                }
            }
        }
    }
}

/// All visited actions lose. Unvisited alternatives keep the decision open.
/// This isolates allocation and proof checks at a fixed visit count.
#[test]
#[ignore = "timing the solver on a wide decision"]
fn throughput_of_wide_proofs() {
    use crate::_testing::{Bounded, Uniform};
    use crate::driver::single;
    use crate::search::StopReason;

    for budget in [128, 512, 1024] {
        let values = vec![-1.; budget as usize + 2];
        let start = std::time::Instant::now();
        for _ in 0..4 {
            let mut s = Search::new(
                Bounded(Bandit {
                    means: &values,
                    arm: None,
                    exact: true,
                }),
                Config {
                    interior: Interior::Uct { c: 2. },
                    ..Config::default()
                },
            );
            s.begin(Spec {
                root: RootPolicy::Interior,
                ..Spec::halving(budget)
            })
            .unwrap();
            single(&mut s, &mut Uniform, 1, || false).unwrap();
            assert_eq!(s.outcome().visits().0, u64::from(budget));
            assert_eq!(s.outcome().stop_reason(), Some(StopReason::Budget));
            assert_eq!(s.outcome().played_action(), Some(budget as usize));
        }
        println!("budget={budget} elapsed={:?}", start.elapsed());
    }
}

/// A solved draw should stay available for play, but cannot profit from more visits while a win might still exist outside the shortlist.
#[test]
fn a_proven_draw_leaves_budget_for_unseen_wins() {
    use crate::_testing::{Bounded, Uniform};
    use crate::search::{_tests::run, StopReason};

    for interior in [
        Interior::Tracking,
        Interior::Regularized,
        Interior::Uct { c: 2. },
        Interior::Puct {
            c: 1.25,
            fpu: 0.2,
            loss: None,
        },
    ] {
        for last in [-1., 1.] {
            let values = [0., -1., last];
            let mut s = Search::new(
                Bounded(Bandit {
                    means: &values,
                    arm: None,
                    exact: true,
                }),
                Config {
                    interior,
                    ..Config::default()
                },
            );
            s.begin(Spec {
                root: RootPolicy::Halving { candidates: 1 },
                noise: Noise::Zero,
                ..Spec::halving(64)
            })
            .unwrap();
            let mut requests = vec![];
            s.step(1, &mut requests);
            s.resolve(
                requests.pop().unwrap().token,
                Evaluation {
                    value: ZeroSum(0.),
                    actions: &[0, 1, 2],
                    priors: &[1., 0., 0.],
                },
            )
            .unwrap();
            s.step(1, &mut requests);
            assert_eq!(s.outcome().played_action(), Some(0));
            if last < 0. {
                // The next visit proves one loss. Removing the remaining unknown move settles the draw without changing any bounds.
                let mut restricted = s.clone();
                restricted.step(1, &mut requests);
                assert_eq!(restricted.outcome().stop_reason(), None);
                let unknown = restricted
                    .outcome()
                    .visit_counts()
                    .find(|&(_, n, _)| n == 0)
                    .unwrap()
                    .0;
                restricted
                    .begin(Spec {
                        exclude: vec![unknown],
                        statistics: crate::search::Statistics::Keep,
                        ..Spec::halving(64)
                    })
                    .unwrap();
                restricted.step(1, &mut requests);
                assert_eq!(restricted.outcome().stop_reason(), Some(StopReason::Solved));
                assert_eq!(restricted.outcome().visits().1, 0);
                assert_eq!(restricted.outcome().played_action(), Some(0));
            }
            run(&mut s, 1, &mut Uniform);
            assert_eq!(s.outcome().stop_reason(), Some(StopReason::Solved));
            assert_eq!(
                s.outcome().played_action(),
                Some(if last > 0. { 2 } else { 0 })
            );
            assert_eq!(s.outcome().visits(), (3, 3));
        }
    }
}
