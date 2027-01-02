//! Tests of the edges of the protocol: empty packets, zero budgets, searches that are not drained, invalid evaluations, and outcomes of restricted roots.

use super::_tests::run;
use super::*;
use crate::_testing::Hashed;
use crate::_testing::othello::Othello;
use crate::driver::{Evaluated, Evaluator, lockstep, single};
use crate::game::ZeroSum;
/// Gives half of the prior to each of the first two legal actions and none to the rest.
struct FirstTwo;

impl Evaluator<Othello> for FirstTwo {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        let mut actions = Vec::new();
        for state in batch {
            actions.clear();
            state.legal_actions(&mut actions);
            let priors = (0..actions.len())
                .map(|i| if i < 2 { 0.5 } else { 0.0 })
                .collect();
            out.push(Evaluated {
                value: ZeroSum(0.0),
                actions: actions.clone(),
                priors,
            });
        }
    }
}

/// Drops the last evaluation of every batch.
struct Short;

impl Evaluator<Othello> for Short {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        Hashed.evaluate(batch, out);
        out.pop();
    }
}

/// Starts a search and evaluates its root, so that the next step places visits.
fn evaluated_root(spec: Spec<u8>) -> Search<Othello> {
    let mut search = Search::new(Othello::new(), Config::default());
    search.begin(spec).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let batch: Vec<&Othello> = requests.iter().map(|r| &r.state).collect();
    let mut out = Vec::new();
    Hashed.evaluate(&batch, &mut out);
    for (r, e) in requests.iter().zip(&out) {
        search.resolve(r.token, e.as_evaluation()).unwrap();
    }
    search
}

#[test]
fn an_empty_packet_leaves_the_search_running() {
    let mut search = evaluated_root(Spec::halving(16));
    let mut requests = Vec::new();
    let report = search.step(0, &mut requests);
    assert_eq!(report.status, Status::Running);
    assert!(requests.is_empty());
    run(&mut search, 4, &mut Hashed);
    assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
}

#[test]
fn a_zero_budget_still_plays_the_best_gumbel_candidate() {
    let search = evaluated_root(Spec::halving(0));
    assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
    let played = search.outcome().played_action();
    assert!(played.is_some());
    // The same draws with a budget of one visit per candidate would pick the same action first, since no value is known yet.
    let scores = search.root_scores();
    let best = (0..scores.len() as u32)
        .max_by(|&a, &b| {
            scores[a as usize]
                .total_cmp(&scores[b as usize])
                .then(b.cmp(&a))
        })
        .unwrap();
    assert_eq!(played, search.store.action(search.root, best));
}

#[test]
fn filling_whole_rounds_matches_greedy_quotas_after_an_uneven_packet() {
    for noise in [Noise::Drawn, Noise::Zero] {
        for saturated in [None, Some(0), Some(2)] {
            let mut search = evaluated_root(Spec {
                noise,
                ..Spec::halving(512)
            });
            let scores = search.root_scores();
            if let Some(e) = saturated {
                search.saturate(e);
            }
            // The first phase ends at 64 visits per action.
            for counts in [[0, 0, 0, 0], [2, 8, 17, 3], [62, 63, 63, 64]] {
                search.root_new.copy_from_slice(&counts);
                for k in [1, 2, 4, 7, 19, 128, 256] {
                    let mut want = counts;
                    for _ in 0..k {
                        let Some(edge) = (0..4)
                            .filter(|&e| Some(e as u32) != saturated && want[e] < 64)
                            .min_by(|&a, &b| {
                                want[a]
                                    .cmp(&want[b])
                                    .then(scores[b].total_cmp(&scores[a]))
                                    .then(a.cmp(&b))
                            })
                        else {
                            break;
                        };
                        want[edge] += 1;
                    }
                    let mut packet = Vec::new();
                    search.allocate_halving(k, &mut packet);
                    let mut got = counts;
                    for (e, visits) in packet {
                        got[e as usize] += u64::from(visits);
                    }
                    assert_eq!(got, want, "{noise:?} {saturated:?} {counts:?} {k}");
                }
            }
        }
    }
}

#[test]
fn halving_keeps_the_highest_ranked_actions_after_reuse_and_exclusion() {
    let mut position = Othello::new();
    for m in [19, 18, 17] {
        position.play(m);
    }
    let mut search = Search::new(position, Config::default());
    search.begin(Spec::halving(60)).unwrap();
    run(&mut search, 3, &mut Hashed);
    let exclude = search.outcome().played_action().unwrap();
    for noise in [Noise::Drawn, Noise::Zero] {
        for candidates in [1, 2, 3, u32::MAX] {
            search
                .begin(Spec {
                    root: RootPolicy::Halving { candidates },
                    noise,
                    statistics: Statistics::Keep,
                    exclude: vec![exclude],
                    ..Spec::halving(60)
                })
                .unwrap();
            let mut rng = search.rng.clone();
            let mut ranked: Vec<_> = search
                .outcome()
                .actions()
                .iter()
                .enumerate()
                .filter_map(|(e, a)| {
                    let g = if noise == Noise::Drawn {
                        rng.gumbel()
                    } else {
                        0.0
                    };
                    (a.action != exclude).then_some((e, g + a.prior.ln()))
                })
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            ranked.truncate(candidates as usize);
            search.prepare_root();
            assert_eq!(search.rng.clone().next_u64(), rng.next_u64());
            let scores = search.root_scores();
            let best = ranked
                .iter()
                .map(|&(e, _)| e)
                .min_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)))
                .unwrap();
            let mut out = Vec::new();
            search.allocate_halving(1, &mut out);
            assert_eq!(out, [(best as u32, 1)]);
            run(&mut search, 1, &mut Hashed);
            let actions = search.outcome().actions();
            for (e, a) in actions.iter().enumerate() {
                assert_eq!(a.new_visits > 0, ranked.iter().any(|&(i, _)| i == e));
            }
        }
    }
}

#[test]
fn a_full_packet_can_meet_a_pending_request_more_than_once() {
    let mut search = evaluated_root(Spec {
        root: RootPolicy::Halving { candidates: 1 },
        ..Spec::halving(u32::MAX)
    });
    let mut requests = Vec::new();
    assert_eq!(search.step(u32::MAX, &mut requests).placed, 1);
    assert_eq!(search.outcome().visits(), (0, 1));
    assert_eq!(search.outcome().node_count(), 2);
    assert_eq!(search.step(u32::MAX, &mut requests).status, Status::Waiting);
    assert_eq!(requests.len(), 1);
    assert_eq!(search.in_flight(), 1);
    assert_eq!(
        search
            .outcome()
            .actions()
            .iter()
            .map(|a| a.new_visits)
            .sum::<u32>(),
        1
    );
    search.cancel();
    assert_eq!(search.outcome().visits(), (0, 0));
    assert!(search.store.stats.flight.iter().all(|&f| f == 0));
}

#[test]
fn a_new_search_needs_a_drained_one() {
    let mut search = evaluated_root(Spec::halving(64));
    let mut requests = Vec::new();
    search.step(8, &mut requests);
    assert!(!search.drained());
    for statistics in [Statistics::Keep, Statistics::Reset] {
        assert_eq!(
            search.begin(Spec {
                statistics,
                ..Spec::halving(8)
            }),
            Err(Error::NotDrained)
        );
    }
    search.cancel();
    assert!(search.drained());
    assert_eq!(search.begin(Spec::halving(8)), Ok(()));
}

#[test]
fn a_token_identifies_one_request_even_after_its_slot_is_reused() {
    let mut search = Search::new(Othello::new(), Config::default());
    search.begin(Spec::halving(8)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let root = requests.pop().unwrap();
    let result = Evaluation {
        value: ZeroSum(0.0),
        actions: &crate::_testing::legal(&root.state),
        priors: &[1.0; 4],
    };
    search.resolve(root.token, result).unwrap();
    search.step(1, &mut requests);
    let leaf = requests.pop().unwrap();
    assert_eq!(leaf.token.index, root.token.index);
    assert_eq!(search.resolve(root.token, result), Err(Error::UnknownToken));
    assert_eq!(search.in_flight(), 1);
    let actions = crate::_testing::legal(&leaf.state);
    search
        .resolve(
            leaf.token,
            Evaluation {
                value: ZeroSum(0.5),
                actions: &actions,
                priors: &vec![1.0; actions.len()],
            },
        )
        .unwrap();
    assert!(search.drained());
}

#[test]
fn independent_searches_cannot_resolve_each_others_requests() {
    let mut first = Search::new(Othello::new(), Config::default());
    let mut second = first.clone();
    let mut requests = Vec::new();
    first.step(1, &mut requests);
    second.step(1, &mut requests);
    let result = Evaluation {
        value: ZeroSum(0.0),
        actions: &crate::_testing::legal(&requests[0].state),
        priors: &[1.0; 4],
    };
    assert_eq!(
        first.resolve(requests[1].token, result),
        Err(Error::UnknownToken)
    );
    assert_eq!(first.resolve(requests[0].token, result), Ok(()));
    assert_eq!(second.resolve(requests[1].token, result), Ok(()));
}

#[test]
fn non_finite_priors_are_rejected() {
    let mut search = Search::new(Othello::new(), Config::default());
    search.begin(Spec::halving(8)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    for bad in [f32::INFINITY, f32::NAN] {
        assert_eq!(
            search.resolve(
                requests[0].token,
                Evaluation {
                    value: ZeroSum(0.0),
                    actions: &crate::_testing::legal(&requests[0].state),
                    priors: &[bad, 1.0, 1.0, 1.0],
                }
            ),
            Err(Error::NonFinitePrior)
        );
    }
}

#[test]
fn a_bad_value_leaves_the_request_open_for_a_retry() {
    let mut search = Search::new(Othello::new(), Config::default());
    search.begin(Spec::halving(8)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let result = Evaluation {
        value: ZeroSum(0.0),
        actions: &crate::_testing::legal(&requests[0].state),
        priors: &[1.0; 4],
    };
    let token = requests[0].token;
    for bad in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(
            search.resolve(
                token,
                Evaluation {
                    value: ZeroSum(bad),
                    ..result
                }
            ),
            Err(Error::NonFiniteValue)
        );
    }
    search.resolve(token, result).unwrap();
    assert_eq!(search.outcome().value(), ZeroSum(0.0));
}

#[test]
fn a_root_response_must_be_a_permutation_of_the_legal_actions() {
    let mut search = Search::new(Othello::new(), Config::default());
    search.begin(Spec::halving(8)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let token = requests[0].token;
    let mut actions = crate::_testing::legal(&requests[0].state);
    let original = search.outcome().actions();
    let mut repeated = actions.clone();
    repeated[0] = repeated[1];
    let mut unknown = actions.clone();
    unknown[0] = u8::MAX;
    for bad in [repeated, unknown] {
        assert_eq!(
            search.resolve(
                token,
                Evaluation {
                    value: ZeroSum(0.0),
                    actions: &bad,
                    priors: &[1.0; 4],
                }
            ),
            Err(Error::InvalidActions)
        );
        assert_eq!(search.outcome().actions(), original);
        assert!(!search.drained());
    }
    actions.reverse();
    search
        .resolve(
            token,
            Evaluation {
                value: ZeroSum(0.0),
                actions: &actions,
                priors: &[1.0; 4],
            },
        )
        .unwrap();
    assert!(search.drained());
    assert_eq!(search.outcome().actions()[0].action, actions[0]);
}

#[test]
fn drivers_reject_surplus_results_before_requesting_proofs() {
    struct Surplus;
    impl Evaluator<Othello> for Surplus {
        fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
            Hashed.evaluate(batch, out);
            out.push(out[0].clone());
        }

        fn take_proof(&mut self, _index: usize) -> Option<Proof<u8>> {
            panic!("a malformed batch has no corresponding proofs");
        }
    }
    let mut search = Search::new(Othello::new(), Config::default());
    assert_eq!(
        single(&mut search, &mut Surplus, 1, || false),
        Err(Error::EvaluationCount)
    );
    assert!(!search.drained());
    assert_eq!(search.outcome().evaluation(), None);
}

#[test]
fn drivers_reject_short_evaluations_and_searches_they_do_not_own() {
    let mut search = Search::new(Othello::new(), Config::default());
    search.begin(Spec::halving(32)).unwrap();
    assert_eq!(
        single(&mut search, &mut Short, 4, || false),
        Err(Error::EvaluationCount)
    );
    let mut searches = vec![Search::new(Othello::new(), Config::default())];
    searches[0].begin(Spec::halving(32)).unwrap();
    assert_eq!(
        lockstep(&mut searches, &mut Short, 1, || false),
        Err(Error::EvaluationCount)
    );
    // The failed rounds left requests in flight, which no driver can finish.
    assert!(!search.drained());
    assert_eq!(
        single(&mut search, &mut Hashed, 4, || false),
        Err(Error::NotDrained)
    );
    assert_eq!(
        lockstep(&mut searches, &mut Hashed, 1, || false),
        Err(Error::NotDrained)
    );
}

#[test]
fn the_principal_variation_starts_with_the_played_action() {
    let mut search = Search::new(Othello::new(), Config::default());
    search.begin(Spec::halving(400)).unwrap();
    run(&mut search, 4, &mut Hashed);
    let favorite = search.outcome().played_action().unwrap();
    assert_eq!(search.outcome().principal_variation()[0], favorite);
    // Kept statistics favor the excluded action, which the line must still avoid.
    search
        .begin(Spec {
            exclude: vec![favorite],
            statistics: Statistics::Keep,
            ..Spec::halving(4)
        })
        .unwrap();
    run(&mut search, 4, &mut Hashed);
    let played = search.outcome().played_action().unwrap();
    assert_ne!(played, favorite);
    assert_eq!(search.outcome().principal_variation()[0], played);
}

#[test]
fn excluding_every_positive_prior_still_plays_an_action() {
    let mut actions = Vec::new();
    Othello::new().legal_actions(&mut actions);
    for root in [RootPolicy::Halving { candidates: 16 }, RootPolicy::Interior] {
        let mut search = Search::new(Othello::new(), Config::default());
        search
            .begin(Spec {
                root,
                exclude: actions[..2].to_vec(),
                ..Spec::halving(16)
            })
            .unwrap();
        run(&mut search, 4, &mut FirstTwo);
        let played = search.outcome().played_action().unwrap();
        let rule = crate::root::Rule::GREEDY;
        let fallback = search
            .outcome()
            .tree_targets(crate::root::TreeReadout::prior(rule, 0.))
            .unwrap();
        let n = fallback.policy.len() as f64;
        assert!(
            fallback
                .policy
                .iter()
                .all(|(a, p)| actions[2..].contains(a) && *p == 1. / n)
        );
        assert!(actions[2..].contains(&played), "{root:?}");
        assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
        let policy = search.outcome().improved_policy();
        assert_eq!(policy.iter().map(|a| a.1).sum::<f64>(), 1.0);
        assert!(
            policy
                .iter()
                .all(|&(a, p)| actions[2..].contains(&a) || p == 0.0)
        );
    }
}
