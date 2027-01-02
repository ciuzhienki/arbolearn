//! Isolation of a destination, timing of evidence, and step accounting.

use super::*;

#[test]
fn update_uses_the_probability_before_the_outcome() {
    let mut count = Count::default();
    count.add(false, Some(0.9));
    assert!((count.trust - 1. / 6.).abs() < 1e-12);
    assert_eq!(count.rate(Rule::Drop, 0.9, false), 1. / 3.);
    count.add(true, Some(0.9));
    assert!((count.trust - 9. / 34.).abs() < 1e-12);
    assert_eq!(count.rate(Rule::Drop, 0.9, false), 0.5);
}

#[test]
fn a_blocked_delivery_is_still_evidence() {
    let mut yes = Count::default();
    let mut no = Count::default();
    for outcome in [2, -1] {
        yes.add(outcome != -2, Some(0.75));
        no.add(outcome != -2, Some(0.5));
    }
    assert!(yes.trust > 0.5);
    assert_eq!(no.trust, 0.5);
    assert_eq!(yes.hits, 2);
    assert_eq!(yes.rate(Rule::Fixed(0.5), 0.75, false), 0.8125);
    assert_eq!(yes.rate(Rule::Slots, 0.75, true), 1.);
}

#[test]
fn target_step_counts_and_practice_feedback() {
    let mut rng = Rng::new(9);
    let mut target = Target::new(&mut rng);
    let labels = target.probe(&mut rng, 0);
    assert_eq!(target.calls, 98);
    let plan = Plan::new(labels, None, 0, &[]);
    for &m in &plan.prior {
        assert_eq!(m, 0.5)
    }
    let attempts = target.practice(&mut rng, 0, plan.groups);
    assert_eq!(target.calls, 266);
    let stats = plan.start(
        Rule::Practice,
        &attempts.map(|(a, t)| (a, t == 7 || t == 11)),
    );
    assert_eq!(stats.iter().map(|s| s.n).sum::<u32>(), 56);
    assert!(matches!(stats.iter().map(|s| s.hits).sum::<u32>(), 22 | 23));
    let mut visits = stats
        .iter()
        .map(|s| s.n)
        .filter(|&n| n > 0)
        .collect::<Vec<_>>();
    visits.sort();
    assert_eq!(visits, [11, 11, 11, 11, 12]);
    let hidden = plan.start(
        Rule::Evidence,
        &attempts.map(|(a, t)| (a, t == 7 || t == 11)),
    );
    assert!(hidden.iter().all(|s| s.n == 0));
}
