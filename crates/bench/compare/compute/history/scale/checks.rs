use super::*;
use dynamics::{Cell, SITES, TEST, Table, act, evaluate, position, target};

#[test]
fn all_and_single_agree() {
    for ramp in [true, false] {
        let mut law = Law::new(ramp, 444);
        for multiplier in [1., 0.] {
            law.sign *= multiplier;
            let tape = Tape::new(law, 55, 80);
            for budget in [140, 280] {
                let counts = planner::allocate(&tape, 987, budget, 7, None).counts;
                let data = tape.observe(&counts);
                let all = local::all(budget, &counts, &data);
                assert_eq!(all.len(), 63);
                for (k, actions) in all.iter().enumerate() {
                    assert_eq!(*actions, local::one(k, budget, &counts, &data));
                }
                assert_eq!(all[0], all[if budget == 140 { 4 } else { 3 }]);
            }
        }
    }
}

#[test]
fn fixed_allocation_is_blind_to_the_shift() {
    let a = Tape::new(Law::new(true, 35), 22, 80);
    let b = Tape::new(Law::new(false, 14), 64, 80);
    for budget in [140, 280] {
        let scheme = planner::allocate(&a, 13, budget, 7, None);
        assert_eq!(scheme, planner::allocate(&b, 13, budget, 7, None));
        assert_eq!(scheme.counts.iter().sum::<usize>(), budget);
        assert!(
            scheme
                .counts
                .iter()
                .all(|&n| (budget / 28..=80).contains(&n))
        );
    }
    for i in 0..SITES {
        assert!((0..TEST).all(|j| position(i) != target(j)));
    }
}

#[test]
fn zero_signal_has_no_preferred_sign() {
    let cells = [Table::default(); SITES];
    let results = local::all(140, &[7; SITES], &cells);
    assert!(results.iter().all(|p| p.iter().flatten().all(|&a| a == 0)));
}

#[test]
fn packed_actions_round_trip() {
    let input = std::array::from_fn(|j| std::array::from_fn(|i| (j + i) % 3));
    let bytes = pack(&input);
    assert_eq!(bytes.len(), 63);
    for (i, &v) in input.iter().flatten().enumerate() {
        assert_eq!(v as u8, (bytes[i / 4] >> (2 * (i % 4))) & 3);
    }
}

#[test]
fn exact_optimum_and_null_support() {
    let mut law = Law::new(false, 404);
    law.sign = 0.;
    let check = Evaluator::new(law);
    let optimal = check.tables.map(|t| act(&t));
    let score = check.positions.score(&optimal);
    let (largest, _) = check.worst(&optimal);
    assert_eq!(score.mean, score.outer_mean);
    assert!(score.peak.abs() < 1e-14 && largest.abs() < 1e-14);
}

#[test]
fn individual_start_may_lose_more_than_average() {
    let mut table = [Cell { r: 0., p: 0.5 }; 18];
    table[0].r = 0.59;
    let best = act(&table);
    let bad = [1; 6];
    let loss = starts(&table, &best)[0] - starts(&table, &bad)[0];
    assert_eq!(loss, 0.59);
    assert!(evaluate(&table, best) - evaluate(&table, bad) < 0.10);
}
