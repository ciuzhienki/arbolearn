//! Compare sparse reads with complete reports and independent action labels.

use super::*;

// Independent dense walk. Neither the labels nor the full report can
// serve as an oracle for the other's sparse ordering or support.
pub(super) fn compare_valued<G: Environment>(out: &Outcome<'_, G>) {
    use crate::root::{Branch, BranchRule, DecisionAudit, PriorUpdate, Rule, Target};
    use crate::search::NodeKind;

    let node = out.root_node();
    let NodeKind::Decision(player) = node.kind() else {
        let invalid = Rule::Elite(0);
        assert_eq!(
            out.targets_with(invalid),
            Err(crate::root::Error::NoDecision)
        );
        assert_eq!(
            out.evaluate_tree(Target::Weighted(invalid)),
            Err(crate::root::Error::NoDecision)
        );
        return;
    };
    let mut branches = Vec::new();
    let mut priors = Vec::new();
    let mut positive = false;
    for (i, edge) in node.edges().enumerate() {
        if out.search.excluded(i as u32) {
            continue;
        }
        positive |= edge.prior > 0.;
        if let Some(value) = edge.value() {
            branches.push(Branch {
                action: edge.action,
                value,
                visits: edge.visits,
            });
            priors.push(edge.prior);
        }
    }
    if branches.is_empty() {
        check_empty_rules(out);
    }
    if !positive {
        priors.fill(1.);
    }
    for rule in [
        BranchRule::from(Rule::Visits),
        Rule::Argmax.into(),
        PriorUpdate::new(0.7).into(),
    ] {
        let expected = rule.evaluate_root(player, branches.clone(), Some(priors.clone()));
        assert_eq!(out.evaluate_tree(Target::from(rule)), expected);
        assert_eq!(
            out.targets_with_cost(rule),
            expected.map(|r| (r.targets(), r.cost()))
        );
    }
    let visited: Vec<_> = branches
        .iter()
        .filter(|b| b.visits > 0)
        .map(|b| b.action)
        .collect();
    if let Some(&selected) = visited.last() {
        let mut calls = Vec::new();
        let label = |a: &G::Action| Some(*a == visited[0]);
        let expected = DecisionAudit::from_branches(player, &selected, branches, label);
        let actual = out.audit_action(selected, |a| {
            calls.push(*a);
            label(a)
        });
        assert_eq!(actual, expected);
        assert_eq!(calls, visited);
    }
}

// An invalid parameter can be diagnosed without a selection. A valid
// elite count depends on the width and cannot create a decision.
fn check_empty_rules<G: Environment>(out: &Outcome<'_, G>) {
    use crate::root::{BranchRule, Error, PriorUpdate, Rule, Target};

    for (rule, error) in [
        (BranchRule::from(Rule::Elite(1)), Error::NoDecision),
        (Rule::Elite(0).into(), Error::InvalidRule),
        (Rule::Boltzmann(0.).into(), Error::InvalidRule),
        (Rule::EpsilonGreedy(2.).into(), Error::InvalidRule),
        (PriorUpdate::new(-1.).into(), Error::InvalidRule),
    ] {
        assert_eq!(out.targets_with(rule), Err(error));
        assert_eq!(out.targets_with_cost(rule), Err(error));
        assert_eq!(out.evaluate_tree(Target::from(rule)), Err(error));
    }
}

#[test]
fn compact_readout_matches_dense_and_sampled_at_either_scratch_width() {
    use crate::root::{BranchRule, PriorUpdate, PriorValue, Rule, Target};
    use crate::sampled;
    use crate::search::_throughput::Wide;
    use crate::search::{Evaluation, RootPolicy};

    // The mask cuts out the only positive prior. Every eligible action
    // therefore has the same prior, and each survivor receives one visit.
    for candidates in [64, 128, 512] {
        let mut s = Search::new(Wide(None), Config::default());
        s.begin(Spec {
            root: RootPolicy::Halving { candidates },
            exclude: vec![77],
            ..Spec::halving(candidates)
        })
        .unwrap();
        let mut jobs = Vec::new();
        s.step(1, &mut jobs);
        let mut priors = vec![0.; 4096];
        priors[77] = 1.;
        let moves: Vec<_> = (0..4096).collect();
        s.resolve(
            jobs[0].token,
            Evaluation {
                actions: &moves,
                priors: &priors,
                value: ZeroSum(0.),
            },
        )
        .unwrap();
        run(&mut s, 8, &mut Uniform);
        let out = s.outcome();
        compare_valued(&out);
        let node = out.root_node();
        let policy: Vec<_> = node
            .edges()
            .filter_map(|edge| {
                let mean = edge.value()?.0;
                assert_ne!(edge.action, 77);
                assert_eq!(edge.visits, 1);
                Some(sampled::Move {
                    action: edge.action,
                    mean,
                    visits: 1,
                    probability: 1. / f64::from(candidates),
                })
            })
            .collect();
        assert_eq!(policy.len(), candidates as usize);
        assert!(
            !node
                .touched_edges()
                .map(|e| e.action)
                .eq(policy.iter().map(|m| m.action))
        );
        let sampled = sampled::Outcome {
            edges: policy.len(),
            information_sets: 1,
            policy,
        };
        for rule in [
            BranchRule::from(Rule::Visits),
            Rule::Argmax.into(),
            Rule::Elite(3).into(),
            Rule::Boltzmann(0.5).into(),
            PriorUpdate::new(0.).into(),
        ] {
            let (labels, cost) = out.targets_with_cost(rule).unwrap();
            let dense = out.evaluate_tree(Target::from(rule)).unwrap();
            assert_eq!(labels, dense.targets());
            assert_eq!(cost, dense.cost());
            let proposals = sampled.targets_with(rule).unwrap();
            assert_eq!(labels.policy, proposals.policy);
            assert_eq!(labels.value.map(|v| v.0), proposals.value);
        }
        let update = PriorUpdate::reverse_kl(1.).with_value(PriorValue::Transfer);
        let dense = out.evaluate_tree(Target::Prior(update)).unwrap();
        assert_eq!(
            out.targets_with_cost(update).unwrap(),
            (dense.targets(), dense.cost())
        );
    }
}

#[test]
fn an_untouched_proof_has_a_value_but_no_audit_vote() {
    use crate::root::{Error, Rule, Target};
    use crate::search::_throughput::Wide;
    use crate::search::{Evaluation, Proof};

    let mut s = Search::new(Bounded(Wide(None)), Config::default());
    s.begin(Spec::halving(0)).unwrap();
    let mut requests = Vec::new();
    s.step(1, &mut requests);
    let actions: Vec<_> = (0..4096).collect();
    let mut priors = vec![1.; 4096];
    priors[4095] = 0.;
    let value = ZeroSum(4095. / 4096.);
    s.resolve_exact(
        requests[0].token,
        Evaluation {
            actions: &actions,
            priors: &priors,
            value,
        },
        &Proof::decision(4095, 1),
    )
    .unwrap();
    run(&mut s, 1, &mut Uniform);
    let out = s.outcome();
    compare_valued(&out);
    assert_eq!(out.root_node().touched_count(), 0);
    let row = out.evaluate_tree(Target::Weighted(Rule::Argmax)).unwrap();
    assert_eq!(
        row.slots()
            .map(|(b, p)| (b.action, b.value, b.visits, p))
            .collect::<Vec<_>>(),
        [(4095, value, 0, 1.)]
    );
    assert_eq!(
        out.audit_action(4095, |_| panic!("unvisited label")),
        Err(Error::NoVisits)
    );
}

#[test]
fn retained_root_audits_stop_at_the_first_missing_label_and_skip_empty_support() {
    use crate::root::{Error, PriorUpdate, PriorValue, Target};
    use crate::search::_throughput::Wide;

    let mut s = Search::new(Wide(None), Config::default());
    s.begin(Spec::halving(64)).unwrap();
    run(&mut s, 4, &mut Uniform);
    let visited: Vec<_> = s
        .outcome()
        .root_node()
        .edges()
        .filter(|e| e.visits > 0)
        .map(|e| e.action)
        .collect();
    assert!(visited.len() > 2);
    let mut calls = Vec::new();
    let audit = s.outcome().audit_action(visited[2], |a| {
        calls.push(*a);
        (*a != visited[1]).then_some(false)
    });
    assert_eq!(audit, Err(Error::Dimensions));
    assert_eq!(calls, &visited[..2]);

    // Mask every valued edge, then forget visits while retaining the slots.
    for (statistics, exclude) in [(Statistics::Keep, visited), (Statistics::Reset, vec![])] {
        s.begin(Spec {
            statistics,
            exclude,
            ..Spec::halving(0)
        })
        .unwrap();
        run(&mut s, 4, &mut Uniform);
        let out = s.outcome();
        compare_valued(&out);
        assert_eq!(
            out.audit_action(0, |_| panic!("empty support")),
            Err(Error::NoVisits)
        );
        // A charge on the actor alone is incompatible with ZeroSum,
        // including when there are no labels to price.
        let soft = PriorUpdate::new(1.).with_value(PriorValue::Soft);
        assert_eq!(out.targets_with(soft), Err(Error::InvalidRule));
        assert_eq!(
            out.evaluate_tree(Target::Prior(soft)),
            Err(Error::InvalidRule)
        );
    }
}

#[test]
fn wide_targets_keep_the_order_of_a_dense_report() {
    use crate::search::_throughput::Wide;
    use crate::search::RootPolicy;
    for transform in [Transform::Standardized, Transform::Gumbel] {
        let mut s = Search::new(
            Wide(None),
            Config {
                transform,
                ..Config::default()
            },
        );
        compare(&s);
        for (candidates, budget) in [(16, 0), (16, 64), (1024, 1024), (1, 1)] {
            s.begin(Spec {
                root: RootPolicy::Halving { candidates },
                ..Spec::halving(budget)
            })
            .unwrap();
            run(&mut s, 8, &mut Hashed);
            compare(&s);
            let priors = s.target_priors(4096, &Pruning::default());
            assert!(
                priors
                    .iter()
                    .zip(s.outcome().root_node().edges())
                    .all(|(&p, e)| p == e.prior)
            );
            s.begin(Spec {
                exclude: vec![1, 2, 42, 77, 2048],
                statistics: Statistics::Keep,
                ..Spec::halving(8)
            })
            .unwrap();
            run(&mut s, 8, &mut Hashed);
            compare(&s);
        }
    }
}
