use super::*;
use crate::root::{Rule, TrainingTargets};

fn branch(next: usize, reward: f64) -> Vec<Branch> {
    vec![Branch::new(1., next, reward)]
}

fn task() -> Mdp {
    Mdp::new(
        1,
        vec![
            vec![branch(2, 3.), vec![], branch(2, 1.)],
            vec![branch(0, 0.), branch(2, 100.), branch(2, 2.)],
            vec![vec![], vec![], vec![]],
        ],
    )
    .unwrap()
}

fn target(policy: Vec<(usize, f64)>) -> TrainingTargets<usize> {
    TrainingTargets {
        policy,
        value: None,
    }
}

#[test]
fn support_includes_rare_moves_and_excludes_unobserved_legal_moves() {
    let task = task();
    let a = target(vec![(2, 0.25), (0, 0.5), (0, 0.25), (1, 0.)]);
    let b = target(vec![(2, 1.), (0, f64::from_bits(1))]);
    let empty = target(vec![]);
    let first = task.mixture_from_targets([(1, &b), (0, &a)]).unwrap();
    assert_eq!(first[0], [0.75, 0., 0.25]);
    assert_eq!(first[1], [f64::from_bits(1), 0., 1.]);
    assert_eq!(first[2], [0.; 3]);
    let second = task
        .mixture_from_targets([(0, &a), (2, &empty), (1, &a)])
        .unwrap();
    let kept = task.mixture_union(&[&first, &second]).unwrap();
    assert_eq!(kept.legal(0).unwrap(), [0, 2]);
    assert_eq!(kept.legal(1).unwrap(), [0, 2]);
    assert!(kept.outcomes(1, 1).is_none());
    let solved = kept.value_iteration(1., 0., 2).unwrap();
    assert_eq!(solved.values, [3., 3., 0.]);
    assert_eq!(task.value_iteration(1., 0., 2).unwrap().values[1], 100.);
    let result = kept.compare_mixtures(&first, &second, 1., 2).unwrap();
    assert_eq!(result.baseline, 2.);
    assert_eq!(result.candidate, 2.375);
    assert_eq!(result.states[0].contribution, 0.);
    assert_eq!(result.states[1].contribution, 0.375);
    assert_eq!(result.residual(), 0.);
    for rows in [first, second] {
        let exact = task.evaluate_mixture(&rows, 1., 2).unwrap();
        assert_eq!(exact, kept.evaluate_mixture(&rows, 1., 2).unwrap());
        assert!(solved.values.iter().zip(exact).all(|(v, x)| *v >= x));
    }
}

#[test]
fn invalid_inputs_cannot_make_a_new_mask_or_keep_a_stale_label() {
    let task = task();
    let a = target(vec![(0, 1.)]);
    let empty = target(vec![]);
    for (id, bad) in [
        (0, target(vec![(1, 1.)])),
        (0, target(vec![(0, 0.3)])),
        (0, target(vec![(3, 0.), (2, 1.)])),
        (0, empty.clone()),
        (2, a.clone()),
    ] {
        assert_eq!(
            task.mixture_from_targets([(id, &bad), (1, &a)]),
            Err(Error::Policy { state: id })
        );
    }
    assert_eq!(
        task.mixture_from_targets([(1, &a)]),
        Err(Error::Policy { state: 0 })
    );
    assert_eq!(
        task.mixture_from_targets([(1, &a), (1, &a)]),
        Err(Error::Policy { state: 1 })
    );
    assert_eq!(
        task.mixture_from_targets([(2, &empty), (2, &empty)]),
        Err(Error::Policy { state: 2 })
    );
    assert_eq!(task.mixture_from_targets([(5, &a)]), Err(Error::Shape));
    let good = [[1., 0., 0.], [1., 0., 0.], [0.; 3]];
    assert_eq!(
        task.mixture_union(&[&good[..], &good[..2]]).unwrap_err(),
        Error::Shape
    );
    assert_eq!(
        task.mixture_union(&[] as &[[[f64; 3]; 3]]).unwrap_err(),
        Error::Shape
    );
    for (id, row) in [
        (0, [0., 1., 0.]),
        (1, [0., f64::NAN, 0.]),
        (2, [0., 0., 1.]),
    ] {
        let mut bad = good;
        bad[id] = row;
        assert_eq!(
            task.mixture_union(&[good, bad]).unwrap_err(),
            Error::Policy { state: id }
        );
    }
}

#[test]
fn one_hot_mixtures_keep_the_same_slots_and_ties_as_deterministic_proposals() {
    let task = task();
    let a = [Some(2), Some(0), None];
    let b = [Some(2), Some(2), None];
    let mixed = |policy: [Option<usize>; 3]| {
        policy.map(|choice| std::array::from_fn::<_, 3, _>(|a| f64::from(choice == Some(a))))
    };
    let left = task.policy_union(&[a, b]).unwrap();
    let right = task.mixture_union(&[mixed(a), mixed(b)]).unwrap();
    for m in [left, right] {
        let plan = m.lookahead(1., 2, Rule::GREEDY, None).unwrap();
        assert_eq!(plan.source.at(1).unwrap().values, [(0, 1.), (2, 2.)]);
        assert_eq!(m.legal(0).unwrap(), [2]);
    }
}

#[cfg(feature = "search")]
#[test]
fn search_targets_round_trip_through_a_restricted_model() {
    use crate::{
        rl::{
            Discrete,
            planning::{FiniteModel, Planner},
        },
        search::Noise,
    };
    let task = task();
    let restricted = task
        .policy_union(&[[Some(0), Some(2), None], [Some(2), Some(0), None]])
        .unwrap();
    let obs = [Discrete::new(1, [2, 0]), Discrete::new(0, [0, 2])];
    let mut planner = Planner::new(FiniteModel::new(&restricted, 1., None).unwrap(), 32);
    planner.spec.noise = Noise::Zero;
    let labels = planner
        .recurrent()
        .inspect(obs.iter().map(|x| (42, x)), |x, tree| {
            (
                x.state,
                tree.training_targets(),
                tree.targets_with(Rule::Visits).unwrap(),
            )
        })
        .unwrap();
    let rows = task
        .mixture_from_targets(labels.iter().map(|(s, row, _)| (*s, row)))
        .unwrap();
    assert_eq!(rows[1][1], 0.);
    let union = task.mixture_union(std::slice::from_ref(&rows)).unwrap();
    for (s, row) in rows.iter().enumerate() {
        let support = row
            .iter()
            .enumerate()
            .filter_map(|(a, &p)| (p > 0.).then_some(a))
            .collect::<Vec<_>>();
        assert_eq!(union.legal(s).unwrap(), support);
    }
    let expected = task.evaluate_mixture(&rows, 1., 2).unwrap();
    assert_eq!(expected, restricted.evaluate_mixture(&rows, 1., 2).unwrap());
    assert_eq!(expected, union.evaluate_mixture(&rows, 1., 2).unwrap());
    // Every visited action is proposed by the visit policy, even if its improved mass was zero.
    let visits = task
        .mixture_from_targets(labels.iter().map(|(s, _, row)| (*s, row)))
        .unwrap();
    let visited = task.mixture_union(&[visits]).unwrap();
    assert_eq!(visited.legal(1).unwrap(), [0, 2]);
    assert_eq!(visited.legal(0).unwrap(), [0, 2]);
}
