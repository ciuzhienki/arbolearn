//! Exercise the skipped and reopened intervals as well as the public stopping rule.

use super::*;
use crate::{Branch, Solution};

fn edge(next: usize, reward: f64, discount: f64) -> Vec<Branch> {
    vec![Branch {
        discount,
        ..Branch::new(1., next, reward)
    }]
}

fn check(model: &Mdp, limit: usize) -> Solution {
    let dense = model.dense_value_iteration(1., 0., limit).unwrap();
    let result = model.screened_value_iteration(1., 0., limit).unwrap();
    assert_eq!(result.actions, dense.actions);
    assert_eq!(result.sweeps, dense.sweeps);
    assert_eq!(result.residual.to_bits(), dense.residual.to_bits());
    assert!(
        result
            .values
            .iter()
            .map(|x| x.to_bits())
            .eq(dense.values.iter().map(|x| x.to_bits()))
    );
    result
}

#[test]
fn local_changes_allow_a_skip_despite_an_unrelated_large_increase() {
    let model = Mdp::new(
        0,
        vec![
            vec![
                edge(0, 1., 1.),
                edge(0, 0., 0.),
                edge(0, -4., 0.),
                edge(0, -5., 0.),
            ],
            vec![edge(1, 1e6, 1.); 4],
        ],
    )
    .unwrap();
    let mut rivals = Rivals::new(&model, &[0.; 2]).unwrap();
    let mut actions = [None; 2];
    let mut next = [0.; 2];
    rivals
        .apply(&model, &mut actions, &[0.; 2], 1., &mut next)
        .unwrap();
    assert_eq!(rivals.bounds[0].successors, 0..1);
    assert!((1.0..1.01).contains(&rivals.bounds[0].ceiling));
    rivals
        .apply(&model, &mut actions, &next, 1., &mut [0.; 2])
        .unwrap();
    // Reopening the constant rival would reset its score to zero. Only skipping it propagates both observed increases.
    assert!((2.0..2.01).contains(&rivals.bounds[0].ceiling));
    check(&model, 30);
}

#[test]
fn a_constant_action_can_catch_a_falling_continuation() {
    let model = Mdp::new(
        0,
        vec![vec![
            edge(0, -1., 1.),
            edge(0, -20.5, 0.),
            edge(0, -40., 1.),
            edge(0, -50., 1.),
        ]],
    )
    .unwrap();
    let result = check(&model, 25);
    assert_eq!(result.values, [-20.5]);
    assert_eq!(result.actions, [Some(1)]);
    assert_eq!(result.sweeps, 21);
    assert_eq!(result.residual, 0.);
}

#[test]
fn reopening_a_tied_earlier_action_restores_its_zero_sign() {
    let model = Mdp::new(
        0,
        vec![
            vec![
                vec![],
                edge(1, -0., 0.),
                edge(1, -1., 0.),
                edge(1, 14., 1.),
                edge(1, 14., 1.),
            ],
            vec![edge(1, -1., 1.); 5],
        ],
    )
    .unwrap();
    assert_eq!(check(&model, 13).actions[0], Some(3));
    assert_eq!(check(&model, 14).actions[0], Some(1));
    assert_eq!(check(&model, 15).values[0].to_bits(), (-0_f64).to_bits());
}

#[test]
fn the_first_legal_slot_and_action_id_can_differ() {
    let mut row = vec![edge(1, -100., 1.); 10];
    row[0] = edge(0, 100., 1.);
    row[1] = edge(1, 0., 1.);
    row[3] = edge(2, 20., 1.);
    let model = Mdp::new(0, vec![row, vec![edge(1, 1., 1.); 10], vec![vec![]; 10]]).unwrap();
    let keep = [1, 3, 4, 5, 6, 7, 8, 9].map(|a| [Some(a), Some(0), None]);
    let kept = model.policy_union(&keep).unwrap();
    assert!(Rivals::new(&kept, &[0.; 3]).is_some());
    for limit in [1, 9, 10, 11, 19, 20, 21] {
        let result = check(&kept, limit);
        assert_eq!(
            result.actions,
            [Some(if limit < 20 { 3 } else { 1 }), Some(0), None]
        );
        assert_eq!(result.residual, 1.);
    }
}

#[test]
fn a_rounded_chance_score_can_jump_by_more_than_the_continuation() {
    let e = f64::EPSILON;
    let law = vec![Branch::new(0.5, 1, 1.), Branch::new(0.5, 1, -1. + 128. * e)];
    let model = Mdp::new(
        0,
        vec![
            vec![
                law,
                edge(1, 64.75 * e, 0.),
                edge(1, -1., 1.),
                edge(1, -1., 1.),
            ],
            vec![edge(1, 0.375 * e, 1.); 4],
        ],
    )
    .unwrap();
    let old = [0., 0.375 * e];
    let mut rivals = Rivals::new(&model, &old).unwrap();
    let mut actions = [None; 2];
    let mut next = [0.; 2];
    rivals
        .apply(&model, &mut actions, &old, 1., &mut next)
        .unwrap();
    assert_eq!(actions[0], Some(1));
    // In units of epsilon the successor moves by 0.375 while the rounded score jumps from 64.25 to 65.
    let mut last = [0.; 2];
    rivals
        .apply(&model, &mut actions, &next, 1., &mut last)
        .unwrap();
    assert_eq!(last[0], 65. * e);
    assert_eq!(actions[0], Some(0));
}

#[test]
fn a_losing_action_can_overflow_after_many_skips() {
    let mut row = vec![edge(0, -f64::MAX / 16., 1.); 4];
    row[0] = edge(0, -f64::MAX / 256., 1.);
    let model = Mdp::new(0, vec![row]).unwrap();
    check(&model, 16);
    assert!(
        model
            .policy_union(&[[Some(0)]])
            .unwrap()
            .value_iteration(1., 0., 241)
            .is_ok()
    );
    assert_eq!(
        model.value_iteration(1., 0., 241).unwrap_err(),
        Error::NonFinite
    );
    assert_eq!(
        model.screened_value_iteration(1., 0., 241).unwrap_err(),
        Error::NonFinite
    );
}

#[test]
fn bypass_inspection_for_narrow_models_and_unsafe_magnitudes() {
    let narrow = Mdp::new(0, vec![vec![edge(0, 1., 1.); 3]]).unwrap();
    assert!(Rivals::new(&narrow, &[0.]).is_none());
    let mut row = vec![edge(0, 1., 1.); 4];
    row[1] = edge(0, -f64::MAX, 1.);
    let huge = Mdp::new(0, vec![row]).unwrap();
    assert!(Rivals::new(&huge, &[0.]).is_none());
    check(&huge, 30);
    assert_eq!(
        huge.screened_value_iteration(1., 0., 0).unwrap_err(),
        Error::Iteration
    );
}
