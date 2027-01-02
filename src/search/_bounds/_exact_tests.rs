//! External proofs must survive the same routing, root constraints and reuse as proofs found by search.

use crate::_testing::dice::{Dice, HOLD, PUSH, face};
use crate::_testing::tictactoe::TicTacToe;
use crate::_testing::{Bounded, Uniform, legal};
use crate::driver::{self, Evaluated, Evaluator};
use crate::game::ZeroSum;
use crate::search::_many_tests::Lottery;
use crate::search::*;

fn position() -> Bounded<TicTacToe> {
    let mut p = TicTacToe::default();
    for cell in [0, 3, 1, 4] {
        p.play(cell);
    }
    Bounded(p)
}

#[test]
fn a_proof_chooses_its_move_even_with_zero_prior_and_no_visits() {
    use crate::root::{BranchRule, PriorUpdate, Rule, Target};

    let mut search = Search::new(position(), Config::default());
    search.begin(Spec::halving(0)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let token = requests[0].token;
    let eval = Evaluation {
        value: ZeroSum(1.0),
        actions: &[2, 5, 6, 7, 8],
        priors: &[0.0, 0.5, 0.1, 0.3, 0.1],
    };
    let proof = Proof::decision(2, 1);
    search.resolve_exact(token, eval, &proof).unwrap();
    assert_eq!(
        search.resolve_exact(token, eval, &proof),
        Err(Error::UnknownToken)
    );
    for exclude in [vec![], vec![2], vec![5], vec![]] {
        let masked = exclude.contains(&2);
        search
            .begin(Spec {
                exclude,
                ..Spec::halving(12)
            })
            .unwrap();
        driver::single(&mut search, &mut Uniform, 1, || false).unwrap();
        let outcome = search.outcome();
        let node = outcome.root_node();
        assert_eq!(node.proof(), outcome.proof());
        assert_eq!(node.bounds_for(1), Some((-1.0, -1.0)));
        assert_eq!(node.bounds_for(2), None);
        let certified = node.edge(2).unwrap();
        assert_eq!(certified.value(), Some(ZeroSum(1.0)));
        assert_eq!(certified.proof(), Some(0));
        assert_eq!(certified.bounds_for(0), Some((1.0, 1.0)));
        assert_eq!(certified.bounds_for(2), None);
        assert!(certified.child.is_none());
        assert!(node.touched_edges().all(|e| e.action != 2));
        // The sparse scan must include a solver's untouched edge only
        // when unmasked, without inventing a visit or prior for it.
        for rule in [
            BranchRule::from(Rule::Argmax),
            Rule::Visits.into(),
            PriorUpdate::new(0.).into(),
        ] {
            assert_eq!(
                outcome.targets_with_cost(rule),
                outcome
                    .evaluate_tree(Target::from(rule))
                    .map(|r| (r.targets(), r.cost()))
            );
        }
        if masked {
            assert_ne!(outcome.played_action(), Some(2));
            assert_eq!(outcome.value(), ZeroSum(1.0));
            assert_eq!(outcome.proof(), Some(1));
            assert_eq!(outcome.action_bounds(2, 0), Some((1.0, 1.0)));
            assert_eq!(
                outcome.improved_policy().into_iter().find(|a| a.0 == 2),
                Some((2, 0.0))
            );
            assert!(search.total_new > 0);
        } else {
            assert_eq!(outcome.stop_reason(), Some(StopReason::Solved));
            assert_eq!(outcome.played_action(), Some(2));
            assert_eq!(outcome.proof(), Some(1));
            assert_eq!(outcome.policy_value(), Some(ZeroSum(1.0)));
            assert_eq!(outcome.action_bounds(2, 1), Some((-1.0, -1.0)));
            assert_eq!(search.total_new, 0);
            for a in outcome.actions() {
                assert_eq!(a.improved, if a.action == 2 { 1.0 } else { 0.0 });
                if a.action == 2 {
                    assert_eq!(a.value, Some(ZeroSum(1.0)));
                    assert_eq!(a.proof, Some(0));
                }
            }
        }
    }
    search.advance(2).unwrap();
    assert_eq!(search.outcome().value(), ZeroSum(1.0));
}

#[test]
fn invalid_proofs_keep_the_request_open() {
    let mut search = Search::new(position(), Config::default());
    search.begin(Spec::halving(10)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let token = requests[0].token;
    let eval = Evaluation {
        value: ZeroSum(1.0),
        actions: &legal(search.root_state()),
        priors: &[1.0; 5],
    };
    let invalid_variances = [vec![0.0, f64::NAN], vec![0.0, -1.0], vec![0.0]];
    let invalid = [
        Proof::decision(9, 1),
        Proof::chance(1),
        Proof::decision(2, 0),
    ];
    for proof in invalid
        .into_iter()
        .chain(invalid_variances.map(|luck| Proof {
            luck,
            ..Proof::decision(2, 1)
        }))
    {
        assert_eq!(
            search.resolve_exact(token, eval, &proof),
            Err(Error::InvalidProof)
        );
        assert!(!search.drained());
        assert_eq!(search.outcome().evaluation(), None);
        assert_eq!(search.outcome().bounds(), Some((-1.0, 1.0)));
    }
    let proof = Proof::decision(2, 1);
    let invalid = Evaluation {
        value: ZeroSum(1.5),
        ..eval
    };
    assert_eq!(
        search.resolve_exact(token, invalid, &proof),
        Err(Error::InvalidProof)
    );
    search.resolve(token, eval).unwrap();
    assert!(search.drained());
    assert_eq!(search.outcome().proof(), None);
    let mut unbounded = Search::new(position().0, Config::default());
    let mut requests = Vec::new();
    unbounded.step(1, &mut requests);
    let token = requests.last().unwrap().token;
    assert_eq!(
        unbounded.resolve_exact(token, eval, &proof),
        Err(Error::InvalidProof)
    );
    unbounded.cancel();
    assert_eq!(
        unbounded.resolve_exact(token, eval, &proof),
        Err(Error::StaleToken)
    );
}

#[test]
fn a_solver_must_respect_the_constant_sum_with_room_for_rounding() {
    for weighted in [false, true] {
        let mut solved = Search::new(
            Lottery::<13> {
                winner: None,
                weighted,
            },
            Config {
                afterstates: true,
                ..Config::default()
            },
        );
        let mut requests = Vec::new();
        solved.step(1, &mut requests);
        let token = requests[0].token;
        let proof = Proof::chance(1);
        let mut eval = Evaluation {
            value: crate::game::GeneralSum::zero(),
            actions: &[],
            priors: &[],
        };
        // All coordinates lie in range, but zero cannot be the return of a lottery paying one unit.
        assert_eq!(
            solved.resolve_exact(token, eval, &proof),
            Err(Error::InvalidProof)
        );
        eval.value = crate::_testing::paid::exact_value(solved.root_state());
        solved.resolve_exact(token, eval, &proof).unwrap();
        assert_eq!(solved.outcome().value(), eval.value);
    }
}

/// Solve only the last five squares. A batch may contain both proofs and ordinary estimates.
#[derive(Default)]
struct Solver(Vec<Option<Proof<u8>>>);

impl Solver {
    fn solve(p: TicTacToe) -> (ZeroSum, Option<Proof<u8>>) {
        if let Some(value) = p.outcome() {
            return (value, None);
        }
        let (a, v, n) = legal(&p)
            .into_iter()
            .map(|a| {
                let mut next = p;
                next.play(a);
                let (v, proof) = Self::solve(next);
                (a, v, 1 + proof.map_or(0, |b| b.length))
            })
            .max_by(|a, b| a.1.of(p.to_move).total_cmp(&b.1.of(p.to_move)))
            .unwrap();
        (v, Some(Proof::decision(a, n)))
    }
}

impl Evaluator<Bounded<TicTacToe>> for Solver {
    fn evaluate(&mut self, batch: &[&Bounded<TicTacToe>], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        self.0.clear();
        Uniform.evaluate(batch, out);
        for (g, result) in batch.iter().zip(out) {
            let (value, proof) = if result.actions.len() <= 5 {
                Self::solve(g.0)
            } else {
                (ZeroSum(0.0), None)
            };
            result.value = value;
            self.0.push(proof);
        }
    }

    fn take_proof(&mut self, index: usize) -> Option<Proof<u8>> {
        self.0[index].take()
    }
}

#[test]
fn the_drivers_route_proofs_with_their_evaluations_and_keep_them_after_a_move() {
    let mut p = TicTacToe::default();
    for cell in [0, 4, 1] {
        p.play(cell);
    }
    let new_search = |position| {
        let mut search = Search::new(position, Config::default());
        search.begin(Spec::halving(1024)).unwrap();
        search
    };
    let mut searches = [
        new_search(Bounded(p)),
        new_search(position()),
        new_search(Bounded(p)),
    ];
    let mut bounded = searches.clone();
    driver::lockstep_bounded(&mut bounded, &mut Solver::default(), 6, 2, || false).unwrap();
    driver::lockstep(&mut searches, &mut Solver::default(), 6, || false).unwrap();
    for (a, b) in bounded.iter().zip(&searches) {
        assert!(a.drained());
        assert_eq!(a.outcome().actions(), b.outcome().actions());
        assert_eq!(a.outcome().proof(), b.outcome().proof());
    }
    assert_eq!(searches[1].total_new, 0);
    assert_eq!(searches[1].outcome().played_action(), Some(2));
    let mut single = new_search(Bounded(p));
    driver::single(&mut single, &mut Solver::default(), 6, || false).unwrap();
    let mut threaded = new_search(Bounded(p));
    driver::threaded(
        &mut threaded,
        &mut [Solver::default(), Solver::default()],
        2,
        || false,
    )
    .unwrap();
    for s in [&mut searches[0], &mut single, &mut threaded] {
        assert!(s.drained());
        assert_eq!(s.outcome().stop_reason(), Some(StopReason::Solved));
        assert_eq!(s.outcome().played_action(), Some(2));
        assert_eq!(s.outcome().value(), ZeroSum(f64::from(p.minimax())));
        // A pipeline may have routed another packet before the final proof arrives. None of those visits should expand a grandchild.
        assert_eq!(s.outcome().node_count(), 7);
        assert!(s.total_new <= 8, "{} visits", s.total_new);
        let mut child = p;
        child.play(2);
        let (value, proof) = Solver::solve(child);
        let proof = proof.unwrap();
        assert_eq!(s.outcome().proof(), Some(1 + proof.length));
        // A solved continuation keeps the certified payoff at any trace length.
        for w in [0., 0.5, 1.] {
            let rule = crate::root::TreeRule::default().with_trace_decay(w);
            let actions = s.outcome().revalue(rule).unwrap();
            assert_eq!(actions.iter().find(|a| a.action == 2).unwrap().value, value);
        }
        assert_eq!(
            s.outcome().principal_variation(),
            vec![2, proof.action.unwrap()]
        );
        assert_eq!(s.outcome().variation(2, 1), Some(vec![2]));
        assert_eq!(
            s.outcome().variation(2, 2),
            Some(vec![2, proof.action.unwrap()])
        );
        s.advance(2).unwrap();
        s.begin(Spec::halving(100)).unwrap();
        assert_eq!(
            s.step(1, &mut Vec::new()).status,
            Status::Finished(StopReason::Solved)
        );
        assert_eq!(s.outcome().played_action(), proof.action);
        assert_eq!(s.outcome().value(), value);
        assert_eq!(s.outcome().proof(), Some(proof.length));
    }
}

#[test]
fn exact_chance_children_back_up_rewards_discounts_and_all_players() {
    use crate::_testing::paid::{Paid, exact_value};
    use crate::game::GeneralSum;
    for seed in 0..32 {
        let root = Paid::<3>::new(seed, 2, 5, true);
        let config = Config {
            afterstates: true,
            ..Config::default()
        };
        let mut search = Search::new(root, config);
        search.begin(Spec::halving(256)).unwrap();
        let mut requests = Vec::new();
        search.step(1, &mut requests);
        let actions = legal(&root);
        let eval = Evaluation {
            value: GeneralSum::zero(),
            actions: &actions,
            priors: &vec![1.0; actions.len()],
        };
        search.resolve(requests.pop().unwrap().token, eval).unwrap();
        search.step(actions.len() as u32, &mut requests);
        assert_eq!(requests.len(), actions.len());
        for request in requests.iter().rev() {
            let value = exact_value(&request.state);
            let eval = Evaluation {
                value,
                actions: &[],
                priors: &[],
            };
            search
                .resolve_exact(request.token, eval, &Proof::chance(1))
                .unwrap();
        }
        assert_eq!(search.outcome().stop_reason(), Some(StopReason::Solved));
        // A proving action is matched to its bound by exact equality.
        // Check every coordinate, including those of losing actions.
        for edge in search.outcome().root_node().edges() {
            let q = edge.value().unwrap();
            for p in 0..GeneralSum::<3>::PLAYERS {
                assert_eq!(
                    edge.bounds_for(p),
                    Some((q.of(p), q.of(p))),
                    "seed={seed} action={} player={p}",
                    edge.action
                );
            }
        }
        assert_eq!(search.outcome().proof(), Some(2));
        assert_eq!(search.outcome().value(), exact_value(&root));
        let action = search.outcome().played_action().unwrap();
        search.advance(action).unwrap();
        assert_eq!(search.outcome().node_count(), 1);
        assert_eq!(search.outcome().value(), exact_value(search.root_state()));
    }
}

#[test]
fn searching_alternatives_preserves_the_luck_of_a_certified_move() {
    let mut p = Dice::new(1);
    p.play(HOLD);
    // Pushing draws on a zero and wins on either other face. Every alternative has expectation zero.
    let mut search = Search::new(
        Bounded(p),
        Config {
            variance: true,
            ..Config::default()
        },
    );
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let value = ZeroSum(p.expectimax());
    let eval = Evaluation {
        value,
        actions: &legal(&p),
        priors: &[1.0; 4],
    };
    let mut proof = Proof::decision(PUSH, 2);
    proof.luck = vec![2.0 / 9.0; 2];
    search
        .resolve_exact(requests[0].token, eval, &proof)
        .unwrap();
    for exclude in [vec![], vec![PUSH], vec![]] {
        let masked = !exclude.is_empty();
        search
            .begin(Spec {
                root: RootPolicy::Interior,
                exclude,
                ..Spec::halving(128)
            })
            .unwrap();
        driver::single(&mut search, &mut Uniform, 1, || false).unwrap();
        let outcome = search.outcome();
        assert_eq!(outcome.played_action() == Some(PUSH), !masked);
        assert_eq!(outcome.visits().1 > 0, masked);
        assert_eq!(outcome.value(), value);
        let expected = if masked { 0.0 } else { value.0 };
        assert!((outcome.policy_value().unwrap().0 - expected).abs() < 1e-12);
        let best = outcome
            .actions()
            .into_iter()
            .find(|a| a.action == PUSH)
            .unwrap();
        assert_eq!(best.value, Some(value));
        assert_eq!(best.proof, Some(1));
        assert_eq!(best.spread, outcome.spread(1));
        assert_eq!(best.spread.unwrap().luck, 2.0 / 9.0);
    }
}

#[test]
fn an_exact_afterstate_keeps_its_distribution_and_variance() {
    let mut p = Dice::new(1);
    p.play(HOLD);
    p.play(PUSH);
    let config = Config {
        afterstates: true,
        variance: true,
        ..Config::default()
    };
    let mut search = Search::new(Bounded(p), config);
    search.begin(Spec::halving(100)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let token = requests[0].token;
    let value = ZeroSum(p.expectimax());
    let eval = Evaluation {
        value,
        actions: &[],
        priors: &[],
    };
    assert_eq!(
        search.resolve_exact(token, eval, &Proof::decision(face(0), 1)),
        Err(Error::InvalidProof)
    );
    let mut proof = Proof::chance(1);
    proof.luck = vec![2.0 / 9.0; 2];
    search.resolve_exact(token, eval, &proof).unwrap();
    for _ in 0..2 {
        let outcome = search.outcome();
        assert_eq!(outcome.stop_reason(), Some(StopReason::Solved));
        assert_eq!(outcome.played_action(), None);
        assert_eq!(outcome.policy_value(), Some(value));
        assert_eq!(outcome.value(), value);
        assert_eq!(outcome.improved_policy().len(), 3);
        for p in 0..2 {
            assert_eq!(
                outcome.spread(p),
                Some(Spread {
                    noise: 0.0,
                    luck: 2.0 / 9.0,
                    error: Some(0.0)
                })
            );
        }
        search.begin(Spec::halving(100)).unwrap();
        search.step(1, &mut requests);
    }
    assert_eq!(requests.len(), 1);
    search.advance(face(0)).unwrap();
    assert_eq!(search.outcome().value(), ZeroSum(0.0));
}
