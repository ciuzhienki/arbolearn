use super::*;
use crate::model::{self, Prediction};
use crate::rl::planning::Deterministic;
use crate::search::{Noise, Spec};

type Tree = ModelSearch<u32, u8, f64>;
type View = Discrete<u32, u8>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn root() -> Prediction<u32, u8, f64> {
    Prediction::Decision {
        handle: 0,
        player: 0,
        value: 1.,
        actions: vec![0, 1],
        priors: vec![1., 1.],
    }
}

fn step(&state: &u32, action: u8) -> std::result::Result<Step<View>, std::io::Error> {
    let s = match (state, action) {
        (0, 0) => 1,
        (0, 1) | (2, _) => 2,
        (1, 1) => 3,
        _ => return Ok(Step::terminal(Discrete::new(4, []), 1.)),
    };
    Ok(Step::new(Discrete::new(s, [0, 1]), 1.))
}

fn run(tree: &mut Tree) -> Result<()> {
    let mut spec = Spec::halving(2);
    spec.noise = Noise::Zero;
    tree.begin(spec)?;
    let mut simulator = Deterministic::new(0.9, step, |_| 1.)?;
    model::single(tree, &mut simulator, 1, || false)?;
    Ok(())
}

const GUARD: SurvivalGuard = SurvivalGuard {
    horizon: NonZeroU32::MIN.saturating_add(2),
    budget: 8,
};

#[test]
fn survival_requires_an_upper_bound_and_a_longer_witness() -> Result<()> {
    let tree = Tree::new(&root(), Default::default())?;
    for budget in 0..=8 {
        let check = SurvivalGuard { budget, ..GUARD }.compare(&tree, 0, 1, step)?;
        assert_eq!(check.calls, budget);
        assert_eq!(check.action, u8::from(budget == 8));
        assert_eq!(
            check.recommended,
            if budget < 5 {
                Survival::Unknown
            } else {
                Survival::Forced(3)
            }
        );
        assert_eq!(
            check.alternative,
            if budget == 8 {
                Survival::Open
            } else {
                Survival::Unknown
            }
        );
    }
    let short = SurvivalGuard {
        horizon: NonZeroU32::MIN.saturating_add(1),
        ..GUARD
    }
    .compare(&tree, 0, 1, step)?;
    assert_eq!(short.recommended, Survival::Open);
    assert_eq!(short.action, 0);
    let agree = GUARD.compare(&tree, 0, 0, step)?;
    assert_eq!(agree.calls, 0);
    assert!(matches!(
        GUARD.compare(&tree, 1, 2, step),
        Err(SurvivalError::Action)
    ));
    Ok(())
}

#[test]
fn cached_decisions_reduce_work_without_changing_statistics() -> Result<()> {
    let mut tree = Tree::new(&root(), Default::default())?;
    run(&mut tree)?;
    let nodes = tree.outcome().node_count();
    let before = tree.outcome().visits();
    let check = GUARD.compare(&tree, 0, 1, step)?;
    assert_eq!((check.action, check.reused, check.calls), (1, 2, 6));
    assert_eq!(tree.outcome().node_count(), nodes);
    assert_eq!(tree.outcome().visits(), before);
    let free = SurvivalGuard {
        horizon: NonZeroU32::MIN,
        budget: 0,
    }
    .compare(&tree, 1, 0, step)?;
    assert_eq!(free.recommended, Survival::Open);
    assert_eq!(free.calls, 0);
    Ok(())
}

#[test]
fn a_horizon_is_not_evidence_of_a_terminal() -> Result<()> {
    let mut tree = Tree::new_with_horizon(&root(), Default::default(), NonZeroU32::MIN)?;
    run(&mut tree)?;
    assert!(!tree.outcome().has_terminal());
    let check = GUARD.compare(&tree, 1, 0, step)?;
    assert_eq!(check.recommended, Survival::Open);
    assert_eq!((check.calls, check.reused), (3, 0));
    let cut = GUARD.compare(&tree, 0, 1, |s, a| {
        let mut row = step(s, a)?;
        row.end = End::Truncated;
        Ok::<_, std::io::Error>(row)
    })?;
    assert_eq!((cut.action, cut.recommended), (0, Survival::Unknown));
    Ok(())
}

#[test]
fn terminal_ties_keep_the_original_action_and_failures_propagate() -> Result<()> {
    let mut tree = Tree::new(&root(), Default::default())?;
    let tie = GUARD.compare(&tree, 0, 1, |_, _| {
        Ok::<_, std::io::Error>(Step::terminal(Discrete::new(3, []), 1.))
    })?;
    assert_eq!(
        (tie.action, tie.recommended, tie.alternative),
        (0, Survival::Forced(1), Survival::Forced(1))
    );
    assert_eq!(
        GUARD.compare(&tree, 0, 1, |_, _| Err("unavailable")),
        Err(SurvivalError::Simulation("unavailable"))
    );
    tree.begin(Spec::halving(4))?;
    tree.step(1, &mut Vec::new());
    assert!(matches!(
        GUARD.compare(&tree, 0, 1, step),
        Err(SurvivalError::Tree)
    ));
    Ok(())
}

#[test]
fn a_stored_action_can_be_excluded_by_the_request() -> Result<()> {
    let mut tree = Tree::new(&root(), Default::default())?;
    let mut spec = Spec::halving(2);
    spec.exclude.push(1);
    tree.begin(spec)?;
    let mut simulator = Deterministic::new(1., step, |_: &View| 0.)?;
    model::single(&mut tree, &mut simulator, 1, || false)?;
    assert!(tree.outcome().allows(0));
    assert!(!tree.outcome().allows(1));
    assert!(!tree.outcome().allows(3));
    for (a, b) in [(0, 1), (1, 0), (1, 1)] {
        assert!(matches!(
            GUARD.compare(&tree, a, b, step),
            Err(SurvivalError::Action)
        ));
    }
    Ok(())
}

#[test]
fn a_witness_restores_the_prefix_after_dead_ends_and_is_empty_on_exhaustion() -> Result<()> {
    let mut tree = Tree::new(&root(), Default::default())?;
    let branch = |state: &u32, action| {
        if *state == 2 && action == 0 {
            Ok(Step::terminal(Discrete::new(4, []), 1.))
        } else {
            step(state, action)
        }
    };
    for remaining in [10, 8] {
        let guard = SurvivalGuard {
            budget: remaining,
            ..GUARD
        };
        let (check, path) = guard.compare_with_witness(&tree, 0, 1, branch)?;
        assert_eq!(check, guard.compare(&tree, 0, 1, branch)?);
        assert_eq!(check.calls, remaining);
        assert_eq!(path, [1, 1, 1]);
        let mut state = 0;
        for action in path {
            let next = branch(&state, action)?;
            assert_eq!(next.end, End::Continuing);
            state = next.observation.state;
        }
        let short = SurvivalGuard {
            budget: remaining - 1,
            ..guard
        };
        let (kept, empty) = short.compare_with_witness(&tree, 0, 1, branch)?;
        assert_eq!(kept.action, 0);
        assert!(empty.is_empty());
        if remaining == 10 {
            run(&mut tree)?;
        }
    }
    Ok(())
}

#[test]
fn a_real_failure_survives_the_horizon_filter() -> Result<()> {
    let mut tree = Tree::new_with_horizon(&root(), Default::default(), NonZeroU32::MIN)?;
    assert!(!tree.outcome().has_terminal());
    tree.begin(Spec::halving(4))?;
    let end = |_: &u32, _: u8| Ok::<_, std::io::Error>(Step::terminal(Discrete::new(8, []), 1.));
    let mut simulator = Deterministic::new(1., end, |_: &View| 1.)?;
    model::single(&mut tree, &mut simulator, 1, || false)?;
    assert!(tree.outcome().has_terminal());
    Ok(())
}

#[test]
fn a_truncated_sibling_cannot_hide_a_surviving_path() -> Result<()> {
    let tree = Tree::new(&root(), Default::default())?;
    for order in [[0, 1], [1, 0]] {
        let branch = |s: &u32, a: u8| {
            let mut row = step(s, a)?;
            if *s == 2 {
                if a == 0 {
                    row.end = End::Truncated;
                }
                row.observation.actions = order.to_vec();
            } else if *s == 0 && a == 1 {
                row.observation.actions = order.to_vec();
            }
            Ok::<_, std::io::Error>(row)
        };
        let (check, path) = SurvivalGuard {
            budget: 10,
            ..GUARD
        }
        .compare_with_witness(&tree, 0, 1, branch)?;
        assert_eq!(check.recommended, Survival::Forced(3));
        assert_eq!(check.alternative, Survival::Open);
        assert_eq!(path, [1, 1, 1]);
    }
    // With only failures and a truncation there is no proof of failure.
    let incomplete = GUARD.compare_all(&tree, 0, |s, a| {
        let mut row = step(s, a)?;
        if *s == 1 && a == 0 {
            row.end = End::Truncated;
        }
        Ok::<_, std::io::Error>(row)
    })?;
    assert_eq!(incomplete.0.recommended, Survival::Unknown);
    assert_eq!(incomplete.0.action, 0);
    assert!(incomplete.1.is_empty());
    Ok(())
}

#[test]
fn the_whole_menu_shares_one_proof_one_budget_and_one_root_mask() -> Result<()> {
    let mut tree = Tree::new(
        &Prediction::Decision {
            handle: 0,
            player: 0,
            value: 1.,
            actions: vec![0, 1, 2, 3],
            priors: vec![4., 3., 2., 0.],
        },
        Default::default(),
    )?;
    let branch = |_: &u32, a| {
        Ok::<_, std::io::Error>(if a >= 2 {
            Step::new(Discrete::new(1, [0, 1]), 1.)
        } else {
            Step::terminal(Discrete::new(4, []), 1.)
        })
    };
    let (check, path) = GUARD.compare_all(&tree, 0, branch)?;
    assert_eq!(check.calls, 3);
    assert_eq!(check.action, 2);
    assert_eq!(path, [2]);
    let (check, path) = SurvivalGuard { budget: 2, ..GUARD }.compare_all(&tree, 0, branch)?;
    assert_eq!(check.recommended, Survival::Forced(1));
    assert_eq!(check.alternative, Survival::Unknown);
    assert_eq!(check.calls, 2);
    assert!(path.is_empty());

    let mut spec = Spec::halving(3);
    spec.noise = Noise::Zero;
    spec.exclude.push(2);
    tree.begin(spec)?;
    let mut simulator = Deterministic::new(1., branch, |_: &View| 1.)?;
    model::single(&mut tree, &mut simulator, 1, || false)?;
    let allowed: Vec<_> = tree.outcome().allowed_edges().map(|e| e.action).collect();
    assert_eq!(allowed, [0, 1, 3]);
    assert_eq!(GUARD.compare_all(&tree, 0, branch)?.1, [3]);
    assert!(matches!(
        GUARD.compare_all(&tree, 2, branch),
        Err(SurvivalError::Action)
    ));
    Ok(())
}

#[test]
fn the_shared_query_combines_failures_and_skips_a_forced_move() -> Result<()> {
    let mut tree = Tree::new(&root(), Default::default())?;
    let tie = |_: &u32, _: u8| Ok::<_, std::io::Error>(Step::terminal(Discrete::new(4, []), 1.));
    let (both, path) = GUARD.compare_all(&tree, 1, tie)?;
    assert_eq!(both.action, 1);
    assert_eq!(both.alternative, Survival::Forced(1));
    assert!(path.is_empty());
    let mut spec = Spec::halving(2);
    spec.exclude.push(1);
    tree.begin(spec)?;
    let mut model = Deterministic::new(1., tie, |_: &View| 0.)?;
    model::single(&mut tree, &mut model, 1, || false)?;
    let (only, path) = GUARD.compare_all(&tree, 0, tie)?;
    assert_eq!(only.calls, 0);
    assert_eq!(only.recommended, Survival::Unknown);
    assert!(path.is_empty());
    Ok(())
}

#[test]
fn exhausted_budget_still_admits_a_cached_later_sibling() -> Result<()> {
    let mut tree = Tree::new(
        &Prediction::Decision {
            handle: 0,
            player: 0,
            value: 1.,
            actions: vec![0, 1, 2],
            priors: vec![1., 0.01, 4.],
        },
        Default::default(),
    )?;
    let branch = |_: &u32, a| {
        Ok::<_, std::io::Error>(if a == 2 {
            Step::new(Discrete::new(1, [0, 1]), 1.)
        } else {
            Step::terminal(Discrete::new(4, []), 1.)
        })
    };
    let mut spec = Spec::halving(2);
    spec.noise = Noise::Zero;
    tree.begin(spec)?;
    let mut simulator = Deterministic::new(1., branch, |_: &View| 1.)?;
    model::single(&mut tree, &mut simulator, 1, || false)?;
    let root = tree.outcome().root_node();
    assert!(root.edge(1).unwrap().child.is_none());
    assert!(root.edge(2).unwrap().child.is_some());
    let mut called = Vec::new();
    // Replaying the terminal consumes the only call. The earlier
    // unexpanded alternative needs a call but the last one is cached.
    let guard = SurvivalGuard { budget: 1, ..GUARD };
    let (check, path) = guard.compare_all(&tree, 0, |s, a| {
        called.push(a);
        branch(s, a)
    })?;
    assert_eq!(called, [0]);
    assert_eq!((check.calls, check.reused), (1, 1));
    assert_eq!(check.recommended, Survival::Forced(1));
    assert_eq!(check.alternative, Survival::Open);
    assert_eq!((check.action, path.as_slice()), (2, [2].as_slice()));
    Ok(())
}
