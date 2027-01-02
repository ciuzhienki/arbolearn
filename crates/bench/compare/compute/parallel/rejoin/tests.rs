//! Small fixtures using static action tables only.

use super::*;
use crate::grid::batch;

fn execute<G: Grid>(task: G, policy: &[usize], budget: u32) -> ResultRow {
    let snapshot = Snapshot::new(task, 17, 29);
    let answer = evaluate::<G, PLAIN>(&snapshot, policy, budget, 11);
    let wave = evaluate::<G, WAVE>(&snapshot, policy, budget, 11);
    let join = evaluate::<G, JOIN>(&snapshot, policy, budget, 11);
    check(&answer, &wave);
    check(&answer, &join);
    assert_eq!(wave.steps, answer.steps);
    assert!(join.steps.iter().zip(answer.steps).all(|(x, y)| *x <= y));
    if budget == 32 {
        assert_eq!(join.steps, [57, 61]);
    }
    if budget == 129 {
        assert_eq!(join.steps, [2074, 4591]);
    }
    if budget == 0 {
        assert_eq!(join.steps, answer.steps);
    }
    answer
}

#[test]
fn partial_draw_has_no_paired_comparison() {
    let row = execute(CliffWalking::slippery(), &[1; 48], 129);
    let d = row.decision.unwrap();
    assert_eq!(row.visits.len(), 129);
    assert_eq!(row.steps, [7656, 8783]);
    assert_eq!(d.best, 3);
    assert_eq!(d.full.slots(), &[0, 3]);
    assert_eq!(row.visits[128].row.reward, -267);
    assert_eq!(d.full.slots().len(), 2);
    let mut counts = d
        .full
        .root()
        .policy
        .iter()
        .map(|m| m.visits)
        .collect::<Vec<_>>();
    counts.sort_unstable();
    assert_eq!(counts, [16, 16, 48, 49]);
    for m in d.paired.policy {
        let common: i32 = row
            .visits
            .iter()
            .filter(|v| v.arm == m.action && v.index < 48)
            .map(|v| v.row.reward)
            .sum();
        assert_eq!(m.mean.to_bits(), (f64::from(common) / 48.).to_bits());
    }
}

#[test]
fn complete_final_round_keeps_all_observed_means() {
    let row = execute(FrozenLake::default(), &[2; 16], 32);
    let d = row.decision.unwrap();
    assert_eq!(d.retained, d.paired);
    assert_eq!(row.steps, [90, 68]);
    assert_eq!(d.full.slots(), &[0, 1]);
    assert_eq!(row.visits[0].row.failures, [128, 0, 0, 0]);
    assert!(row.visits.iter().any(|v| v.row.done && v.row.steps < 100));
}

#[test]
fn independent_streams_are_not_paired() {
    for row in [
        execute(FrozenLake::default(), &[0; 16], 0),
        execute(CliffWalking::slippery(), &[2; 48], 0),
    ] {
        assert!(row.decision.is_none());
        assert_eq!(row.visits.len(), 32);
        assert_eq!(row.steps[1], 0);
    }
}

#[test]
fn first_fall_and_later_falls_remain_separate() {
    let mut env = CliffWalking::slippery();
    let cell = arbolearn::rl::Env::reset(&mut env, &mut Rng::new(9))
        .unwrap()
        .state;
    let root = Snapshot { env, cell, walk: 0 };
    let mut a = [Trial::default(); 4];
    let mut b = a;
    let arms = [0, 1, 2, 3];
    let n = batch::<_, PLAIN>(&root, &[1; 48], &arms, &[51; 4], &mut a);
    let shared = batch::<_, JOIN>(&root, &[1; 48], &arms, &[51; 4], &mut b);
    assert_eq!(a, b);
    assert!(shared < n);
    assert_eq!(a.iter().filter(|r| r.failures[0] & 1 == 1).count(), 1);
    for r in a {
        let events = r.failures.iter().map(|x| x.count_ones()).sum::<u32>();
        assert_eq!(r.reward, -(r.steps as i32) - 99 * events as i32);
    }
}

#[test]
fn even_identical_actions_need_the_same_future_stream() {
    let root = Snapshot::new(CliffWalking::slippery(), 23, 17);
    let mut rows = [Trial::default(); 2];
    let charged = batch::<_, JOIN>(&root, &[1; 48], &[3; 2], &[171, 172], &mut rows);
    assert_eq!(charged, rows[0].steps + rows[1].steps);
    rows = [Trial::default(); 2];
    let charged = batch::<_, JOIN>(&root, &[1; 48], &[3; 2], &[171, 171], &mut rows);
    assert_eq!(rows[0], rows[1]);
    assert_eq!(charged, rows[0].steps + 1);
}
