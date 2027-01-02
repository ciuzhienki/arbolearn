use super::*;
use crate::utility::GeneralSum;

#[test]
fn ties_use_the_mover_and_count_each_visited_slot_once() -> Result<(), Error> {
    let rows = [
        Branch::new(1, GeneralSum([7., -1.])),
        Branch::new(2, GeneralSum([5., -0.])),
        Branch {
            visits: 100,
            ..Branch::new(3, GeneralSum([2., 0.]))
        },
        Branch::new(4, GeneralSum([6., -0.])),
        Branch {
            visits: 0,
            ..Branch::new(5, GeneralSum([0., f64::NAN]))
        },
    ];
    let label = |a: &i32| (*a < 5).then_some(*a > 2);
    let tie = DecisionAudit::from_branches(1, &2, rows, label)?;
    assert_eq!(tie.grade, DecisionGrade::Seen(Ordering::Equal));
    assert!(tie.can_hit());
    assert!(!tie.must_hit());
    assert!(!tie.first_is_optimal);
    assert_eq!(tie.greedy_probability(), 2. / 3.);
    let reversed = DecisionAudit::from_branches(1, &1, rows.into_iter().rev(), label)?;
    assert_eq!(reversed.grade, DecisionGrade::Seen(Ordering::Greater));
    assert!(reversed.first_is_optimal);
    assert_eq!(reversed.greedy_probability(), tie.greedy_probability());
    let hurt = DecisionAudit::from_branches(0, &4, rows, label)?;
    assert_eq!(hurt.grade, DecisionGrade::Hit);
    assert!(!hurt.can_hit());
    let below = DecisionAudit::from_branches(0, &1, rows, label)?;
    assert_eq!(below.grade, DecisionGrade::Seen(Ordering::Less));
    let sure = DecisionAudit::from_branches(0, &4, rows, |a| Some(*a == 1))?;
    assert!(sure.must_hit());
    assert_eq!(sure.greedy_probability(), 1.);
    let unseen = DecisionAudit::from_branches(1, &2, rows, |a| Some(*a == 5))?;
    assert_eq!(unseen.grade, DecisionGrade::Unseen);
    assert_eq!(unseen.greedy_probability(), 0.);
    Ok(())
}

#[test]
fn require_one_selected_slot_and_complete_finite_visited_data() {
    let a = Branch::new(0, 1.);
    let b = Branch::new(1, 2.);
    let audit = |rows| DecisionAudit::from_branches(0, &0, rows, |_| Some(true));
    assert_eq!(audit([b, b]), Err(Error::NoVisits));
    assert_eq!(audit([a, a]), Err(Error::Dimensions));
    assert_eq!(audit([Branch { visits: 0, ..a }, b]), Err(Error::NoVisits));
    assert_eq!(
        DecisionAudit::from_branches(1, &0, [a], |_| Some(false)),
        Err(Error::NoDecision)
    );
    assert_eq!(
        DecisionAudit::from_branches(0, &0, [a, b], |a| (*a == 0).then_some(true)),
        Err(Error::Dimensions)
    );
    let bad = [
        Branch::new(0, GeneralSum([0., 0.])),
        Branch::new(1, GeneralSum([0., f64::INFINITY])),
    ];
    assert_eq!(
        DecisionAudit::from_branches(0, &0, bad, |_| Some(true)),
        Err(Error::NonFinite)
    );
}
