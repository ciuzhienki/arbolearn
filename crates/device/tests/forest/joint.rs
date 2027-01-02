//! The root actor chooses a single policy. Evaluate that policy in fixed player order.

use super::*;
use arbolearn_device::{RootScores, VectorTargets};

pub(super) fn reference(
    actors: &[usize],
    coordinates: [&RootScores; 2],
    outer: Rule,
) -> VectorTargets {
    let actions = coordinates[0].actions;
    let mut policy = vec![0.; actors.len() * actions];
    let mut value = vec![0.; actors.len() * 2];
    for (i, &actor) in actors.iter().enumerate() {
        let slots = i * actions..(i + 1) * actions;
        let q = slots
            .clone()
            .map(|j| coordinates.map(|c| c.scores[j]))
            .collect::<Vec<_>>();
        outer
            .write_vector_targets(
                actor,
                &q,
                Some(&coordinates[0].visits[slots.clone()]),
                Some(&coordinates[0].eligible[slots.clone()]),
                &mut policy[slots],
                &mut value[i * 2..i * 2 + 2],
            )
            .unwrap();
    }
    VectorTargets {
        actions,
        players: 2,
        policy,
        value,
    }
}

pub(super) fn compare(actual: &VectorTargets, expected: &VectorTargets) {
    assert_eq!(
        (actual.actions, actual.players),
        (expected.actions, expected.players)
    );
    for (a, b) in [
        (&actual.policy, &expected.policy),
        (&actual.value, &expected.value),
    ] {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() < 1e-11, "entry {i}: {x} vs {y}");
            if y == 0. {
                assert_eq!(x, 0.);
            }
        }
    }
}

#[test]
fn one_shared_policy_per_actor_and_one_interior_pass_for_all_coordinates() {
    let actors = (0..73).map(|i| usize::from(i % 3 != 0)).collect::<Vec<_>>();
    let roots = actors
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let mut r = Root::new(p);
            r.budget = Some(10 + (i % 31) as u32);
            if p == 1 && i % 2 == 0 {
                r.exclude.push(2);
            }
            r
        })
        .collect::<Vec<_>>();
    for depth in [None, Some(1)] {
        let cfg = Config {
            max_depth: depth,
            ..config()
        };
        let model = table(false);
        let mut f = model.search_forest(&roots, cfg, 3).unwrap();
        #[cfg(feature = "cuda")]
        let mut gpu = model.cuda(0).search_forest(&roots, cfg).unwrap();
        drop(model);
        let original = f.columns().clone();
        if depth == Some(1) {
            #[cfg(feature = "cuda")]
            assert_eq!(gpu.tree_bytes(), 0);
            assert_eq!(f.tree_bytes(), 4 * roots.len());
        }
        for inner in [
            Rule::GREEDY,
            Rule::Argmax,
            Rule::Visits,
            Rule::Boltzmann(2.),
            Rule::Elite(3),
        ] {
            let [a, b] = [0, 1].map(|p| f.revalue(p, inner).unwrap());
            for outer in [
                Rule::Visits,
                Rule::EpsilonGreedy(0.25),
                Rule::Boltzmann(2.),
                Rule::Elite(1),
                Rule::GREEDY,
                Rule::Argmax,
            ] {
                let expected = reference(&actors, [&a, &b], outer);
                let actual = f.targets_parallel(inner, outer, 4).unwrap();
                if depth == Some(1) {
                    let actor_ids: Vec<_> = actors.iter().map(|&p| p as u32).collect();
                    assert_eq!(
                        original.vector_targets(&actor_ids, outer, 1).unwrap(),
                        actual
                    );
                    for (idx, (&visits, q)) in original
                        .visits
                        .iter()
                        .zip(original.qvalues.as_chunks::<2>().0)
                        .enumerate()
                    {
                        assert_eq!(a.scores[idx], if visits == 0 { 0. } else { q[0] });
                        assert_eq!(b.scores[idx], if visits == 0 { 0. } else { q[1] });
                    }
                }
                compare(&actual, &expected);
                assert_eq!(f.targets(inner, outer).unwrap(), actual);
                #[cfg(feature = "cuda")]
                compare(&gpu.targets(inner, outer).unwrap(), &expected);
            }
        }
        assert_eq!(f.columns(), &original);
        #[cfg(feature = "cuda")]
        {
            let before = gpu.columns().unwrap();
            assert_eq!(before.visits, original.visits);
            let labels = gpu
                .targets(Rule::Visits, Rule::EpsilonGreedy(0.25))
                .unwrap();
            let mut again = gpu.revalue(1, Rule::Visits).unwrap();
            let scores = f.revalue(1, Rule::Visits).unwrap();
            let expected = scores.targets(Rule::Visits, 1).unwrap();
            let root = again.run(Rule::Visits).unwrap();
            for (x, y) in root.value.iter().zip(&expected.value) {
                assert!((x - y).abs() < 1e-11);
            }
            assert_eq!(gpu.columns().unwrap(), before);
            assert_eq!(
                gpu.targets(Rule::Visits, Rule::EpsilonGreedy(0.25))
                    .unwrap(),
                labels
            );
        }
    }
}

#[test]
fn failed_root_readouts_do_not_change_later_labels() {
    let model = table(false);
    let roots = [Root::new(0), Root::new(1)];
    let mut f = model.search_forest(&roots, config(), 1).unwrap();
    let expected = f.targets(Rule::GREEDY, Rule::GREEDY).unwrap();
    // Player one breaks the tie between slots 1 and 2 by sharing their mass, even though player zero prefers slot 0.
    assert_eq!(expected.policy, [0., 1., 0., 0., 0., 0.5, 0.5, 0.]);
    assert_eq!(expected.value, [0., 2.5, -2., 7.]);
    assert_eq!(
        f.targets_parallel(Rule::Visits, Rule::GREEDY, 0),
        Err(Error::Config)
    );
    #[cfg(feature = "cuda")]
    let mut gpu = model.cuda(0).search_forest(&roots, config()).unwrap();
    for (inner, outer) in [
        (Rule::Visits, Rule::Elite(2)),
        (Rule::Elite(5), Rule::Visits),
        (Rule::GREEDY, Rule::Boltzmann(0.)),
        (Rule::EpsilonGreedy(-1.), Rule::GREEDY),
    ] {
        assert_eq!(f.targets(inner, outer), Err(Error::Config));
        assert_eq!(f.targets(Rule::GREEDY, Rule::GREEDY).unwrap(), expected);
        #[cfg(feature = "cuda")]
        {
            assert_eq!(gpu.targets(inner, outer), Err(Error::Config));
            assert_eq!(gpu.targets(Rule::GREEDY, Rule::GREEDY).unwrap(), expected);
        }
    }
    let invalid = [Root::new(0), Root::new(3)];
    let mut f = model.search_forest(&invalid, config(), 1).unwrap();
    assert_eq!(
        f.targets(Rule::GREEDY, Rule::Visits),
        Err(Error::Root { row: 1 })
    );
    #[cfg(feature = "cuda")]
    assert_eq!(
        model
            .cuda(0)
            .search_forest(&invalid, config())
            .unwrap()
            .targets(Rule::GREEDY, Rule::Visits),
        Err(Error::Root { row: 1 })
    );
}

#[test]
fn a_near_overflow_mean_rounds_original_counts_once_and_other_policies_as_written() {
    // Each action has one visit. The leading 19 slots all pay MAX to player zero. The last pays ten representable steps less.
    let mut q = [[f64::MAX, 0.]; 20];
    q[19][0] = f64::from_bits(f64::MAX.to_bits() - 10);
    let model = wide(20, 1, q.into_iter().map(terminal).collect(), None);
    let cfg = Config {
        budget: 20,
        root: Some(arbolearn_device::RootPolicy::Halving { candidates: 20 }),
        max_depth: Some(1),
        ..config()
    };
    let roots = [Root::new(1)];
    let mut f = model.search_forest(&roots, cfg, 1).unwrap();
    #[cfg(feature = "cuda")]
    let mut gpu = model.cuda(0).search_forest(&roots, cfg).unwrap();
    assert_eq!(f.columns().visits, [1; 20]);
    for rule in [
        Rule::GREEDY,
        Rule::Visits,
        Rule::Elite(20),
        Rule::Boltzmann(1.),
    ] {
        let mut policy = [0.; 20];
        let mut value = [0.; 2];
        rule.write_vector_targets(1, &q, Some(&[1; 20]), None, &mut policy, &mut value)
            .unwrap();
        // With one visit per action, 10/20 of a step below MAX is a
        // midpoint. Round to its even neighbor. The rounded probability
        // 0.05 is slightly larger than 1/20, lifting the dot back to MAX.
        let exact = if rule == Rule::Visits {
            f64::MAX.next_down()
        } else {
            f64::MAX
        };
        assert_eq!(policy, [0.05; 20]);
        assert_eq!(value, [exact, 0.], "{rule:?}");
        let labels = f.targets(Rule::GREEDY, rule).unwrap();
        assert_eq!(labels.policy, policy);
        assert_eq!(labels.value, value, "{rule:?}");
        #[cfg(feature = "cuda")]
        assert_eq!(gpu.targets(Rule::GREEDY, rule).unwrap(), labels);
    }
}

#[test]
fn an_unvisited_legal_move_has_no_weight_even_at_the_horizon() {
    let model = wide(
        3,
        1,
        [[10., -3.], [20., -1.], [50., 40.]].map(terminal).to_vec(),
        None,
    );
    let cfg = Config {
        budget: 2,
        root: Some(arbolearn_device::RootPolicy::Halving { candidates: 2 }),
        max_depth: Some(1),
        ..config()
    };
    let roots = [Root::new(1)];
    let mut f = model.search_forest(&roots, cfg, 1).unwrap();
    assert_eq!(f.columns().visits, [1, 1, 0]);
    let expected = f.targets(Rule::Visits, Rule::EpsilonGreedy(0.5)).unwrap();
    assert_eq!(expected.policy, [0.25, 0.75, 0.]);
    assert_eq!(expected.value, [17.5, -1.5]);
    #[cfg(feature = "cuda")]
    assert_eq!(
        model
            .cuda(0)
            .search_forest(&roots, cfg)
            .unwrap()
            .targets(Rule::Visits, Rule::EpsilonGreedy(0.5))
            .unwrap(),
        expected
    );
}

#[test]
fn a_first_visit_keeps_the_original_edge_even_below_the_normal_range() {
    let tiny = f64::from_bits(1);
    for reward in [[tiny, -tiny], [-3. * tiny, 5. * tiny], [0.1, -0.1]] {
        let table = wide(6, 1, (0..6).map(|_| terminal(reward)).collect(), None);
        for (budget, depth) in [(6, Some(1)), (29, Some(1)), (29, None)] {
            let cfg = Config {
                budget,
                root: Some(arbolearn_device::RootPolicy::Halving { candidates: 6 }),
                max_depth: depth,
                ..config()
            };
            let roots = [Root::new(1)];
            let mut f = table.search_forest(&roots, cfg, 1).unwrap();
            let labels = f.targets(Rule::GREEDY, Rule::GREEDY).unwrap();
            assert_eq!(labels.value, reward);
            let verify = |c: &arbolearn_device::Columns| {
                assert_eq!(c.qvalues, reward.repeat(6));
                assert_eq!(c.policy_value, reward);
                if reward[0].is_subnormal() {
                    let n = f64::from(budget);
                    let mixed = reward.map(|r| (r / tiny * n / (n + 1.)).round_ties_even() * tiny);
                    assert_eq!(c.value, mixed);
                }
            };
            verify(f.columns());
            #[cfg(feature = "cuda")]
            {
                let mut gpu = table.cuda(0).search_forest(&roots, cfg).unwrap();
                verify(&gpu.columns().unwrap());
                assert_eq!(gpu.targets(Rule::GREEDY, Rule::GREEDY).unwrap(), labels);
            }
        }
    }
}

#[test]
fn a_small_nonconstant_payoff_is_rounded_after_the_weighted_sum() {
    let tiny = f64::from_bits(1);
    let cfg = Config {
        budget: 2,
        root: Some(arbolearn_device::RootPolicy::Halving { candidates: 2 }),
        max_depth: Some(1),
        ..config()
    };
    let roots = [Root::new(1)];
    for (left, right) in [(2., 4.), (3., 7.), (-1., -5.)] {
        let rewards = [[left * tiny, 0.], [right * tiny, 0.]];
        let model = wide(2, 1, rewards.map(terminal).to_vec(), None);
        let expected = [(left + right) * 0.5 * tiny, 0.];
        let mixed = [((left + right) / 3.).round_ties_even() * tiny, 0.];
        let verify = |c: &arbolearn_device::Columns| {
            assert_eq!(c.visits, [1, 1]);
            assert_eq!(c.policy_value, expected);
            assert_eq!(c.value, mixed);
        };
        let mut f = model.search_forest(&roots, cfg, 1).unwrap();
        verify(f.columns());
        let labels = f.targets(Rule::GREEDY, Rule::GREEDY).unwrap();
        assert_eq!(labels.policy, [0.5, 0.5]);
        assert_eq!(labels.value, expected);
        #[cfg(feature = "cuda")]
        {
            let mut gpu = model.cuda(0).search_forest(&roots, cfg).unwrap();
            verify(&gpu.columns().unwrap());
            assert_eq!(gpu.targets(Rule::GREEDY, Rule::GREEDY).unwrap(), labels);
        }
    }
}

#[test]
fn mixed_budgets_retain_compatible_blocks_including_one_visit_lanes() {
    let table = table(false);
    let mut roots = vec![Root::new(0); 35];
    for root in &mut roots {
        root.budget = Some(1);
    }
    let mut flat = table.search_forest(&roots, config(), 3).unwrap();
    assert_eq!(flat.tree_bytes(), 4 * roots.len());
    let rule = Rule::GREEDY;
    assert_eq!(flat.revalue_parallel(0, rule, 0), Err(Error::Config));
    assert_eq!(flat.targets_parallel(rule, rule, 0), Err(Error::Config));
    assert_eq!(flat.targets(rule, Rule::Elite(2)), Err(Error::Config));
    assert_eq!(flat.targets(Rule::Boltzmann(-1.), rule), Err(Error::Config));
    let read = flat.targets(rule, rule).unwrap();
    for row in [0, 17, 34] {
        roots[row].budget = Some(20);
        let mut mixed = table.search_forest(&roots, config(), 3).unwrap();
        assert!(mixed.tree_bytes() > flat.tree_bytes());
        let labels = mixed.targets(rule, rule).unwrap();
        for i in 0..roots.len() {
            let slot = i * read.actions..(i + 1) * read.actions;
            if i != row {
                assert_eq!(labels.policy[slot.clone()], read.policy[slot]);
            } else {
                let mut alone = table.search_forest(&roots[i..=i], config(), 1).unwrap();
                assert_eq!(
                    labels.policy[slot],
                    alone.targets(rule, rule).unwrap().policy
                );
            }
        }
        roots[row].budget = Some(1);
    }
}

#[test]
fn raw_column_labels_validate_every_coordinate_and_return_the_first_bad_row() {
    let n = 4103;
    let mut actors: Vec<u32> = (0..n).map(|i| (i % 2) as u32).collect();
    let mut cols = arbolearn_device::Columns {
        actions: 8,
        players: 2,
        action: vec![0; n],
        visits: [2, 3, 0, 0, 0, 0, 0, 0].repeat(n),
        value: vec![0.; 2 * n],
        improved: vec![0.; 8 * n],
        policy_value: vec![0.; 2 * n],
        qvalues: [vec![2., 0., 1., 4.], vec![f64::NAN; 12]]
            .concat()
            .repeat(n),
    };
    let rule = Rule::GREEDY;
    let got = cols.vector_targets(&actors, rule, 4).unwrap();
    assert_eq!(got, cols.vector_targets(&actors, rule, 1).unwrap());
    for (i, &v) in got.value.as_chunks::<2>().0.iter().enumerate() {
        assert_eq!(v, if i % 2 == 0 { [2., 0.] } else { [1., 4.] });
    }
    assert_eq!(
        cols.vector_targets(&actors[1..], rule, 1),
        Err(Error::Dimensions)
    );
    assert_eq!(cols.vector_targets(&actors, rule, 0), Err(Error::Config));
    actors[n - 1] = 2;
    assert_eq!(
        cols.vector_targets(&actors, rule, 4),
        Err(Error::Root { row: n - 1 })
    );
    cols.qvalues[2076 * 16 + 1] = f64::NAN;
    assert_eq!(
        cols.vector_targets(&actors, rule, 4),
        Err(Error::Numerical { row: 2076 })
    );
}

#[test]
fn a_second_visit_combines_the_initial_prediction_and_a_tiny_sample_before_rounding() {
    let u = f64::from_bits(1);
    // The first expansion returns zero. The second one reaches the terminal action at depth two.
    let table = wide(1, 1, vec![terminal([2. * u, -6. * u])], None);
    let roots = [Root::new(0)];
    let cfg = Config {
        budget: 2,
        ..config()
    };
    let check = |c: &arbolearn_device::Columns| {
        assert_eq!(c.visits, [2]);
        assert_eq!(c.qvalues, [u, -3. * u]);
        assert_eq!(c.policy_value, c.qvalues);
    };
    check(&table.search_columns(&roots, cfg, 1).unwrap());
    #[cfg(feature = "cuda")]
    check(
        &table
            .cuda(0)
            .search_forest(&roots, cfg)
            .unwrap()
            .columns()
            .unwrap(),
    );
}
