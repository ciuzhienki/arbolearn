use super::*;
use dynamics::{Cell, SITES, position};
use planner::{fixed, policy};

#[test]
fn legal_probabilities_and_disjoint_locations() {
    for i in 0..SITES {
        for j in 0..TEST {
            assert_ne!(position(i), target(j));
        }
    }
    for seed in 0..32 {
        for ramp in [true, false] {
            let world = Law::new(ramp, seed);
            for x in [0., world.center, 1.] {
                let exact = world.rows(x).map(|o| o.expected());
                assert!(exact.iter().all(|cell| (0.0..1.).contains(&cell.p)));
            }
        }
    }
}

#[test]
fn no_hidden_shift_at_unaffected_sites() {
    for seed in [0, 2, 17, 150] {
        let world = Law::new(true, seed);
        let mut reverse = world;
        reverse.sign = -world.sign;
        for j in 0..SITES {
            let x = position(j);
            if (x - world.center).abs() >= world.radius {
                let p = |law: Law| law.rows(x).map(|v| v.expected().p);
                assert_eq!(p(world), p(reverse));
            }
        }
        let first = world.rows(world.center)[2].expected().p;
        let other = reverse.rows(world.center)[2].expected().p;
        assert!(((first - other).abs() - 0.24).abs() < 1e-12);
    }
}

#[test]
fn analytic_three_stage_and_strict_ties() {
    let exact = [Cell { r: 1., p: 0.5 }; 18];
    assert_eq!(act(&exact), [0; 6]);
    let value = (3. + 2. * 0.95 + 0.95 * 0.95) / 3.;
    assert!((evaluate(&exact, [0; 6]) - value).abs() < 1e-12);
}

#[test]
fn geometric_designs_do_not_use_observations() {
    let a = Tape::new(Law::new(true, 1), 45, 160);
    let b = Tape::new(Law::new(false, 6), 21, 160);
    for t in [140, 280] {
        for design in 0..8 {
            assert_eq!(
                allocate(&a, 10, t, design, None),
                allocate(&b, 10, t, design, None)
            );
        }
        let count = fixed(2, 10, t);
        assert_eq!(count.iter().sum::<usize>(), t);
        assert_eq!(count.iter().max().unwrap() - count.iter().min().unwrap(), 1);
        assert_eq!(fixed(0, 10, t).iter().filter(|&&n| n > 0).count(), 7);
        assert_eq!(fixed(1, 10, t).iter().filter(|&&n| n > 0).count(), 14);
    }
}

#[test]
fn exact_budgets_and_prefixes() {
    let tape = Tape::new(Law::new(false, 123), 321, 160);
    for t in [140, 280] {
        for i in 0..25 {
            let selected = allocate(&tape, 7, t, i, (i == 24).then_some(0.5));
            let counts = selected.counts;
            let data = tape.observe(&counts);
            for (j, site) in data.iter().enumerate() {
                if counts[j] == 0 {
                    assert!(site.iter().all(|v| v.r == 0. && v.p == 0.));
                }
                assert!(site[12..].iter().all(|v| v.p == 0.));
            }
            assert_eq!(counts.iter().sum::<usize>(), t);
            if (4..24).contains(&i) {
                let g = if i < 8 { i - 4 } else { (i - 8) / 4 };
                let base = t / 4 * (2 + g % 2);
                let mut rebuilt = fixed(if g < 2 { 0 } else { 2 }, 7, base);
                for site in selected.picks {
                    rebuilt[site as usize] += (t - base) / 7;
                }
                assert_eq!(rebuilt, counts);
            }
            for rule in 0..6 {
                let actions = policy(rule, &counts, &data);
                assert!(actions.iter().flatten().all(|&a| a < 3));
                if rule == 0 {
                    assert!(actions.iter().all(|row| *row == actions[0]));
                }
            }
        }
    }
}

#[test]
#[should_panic]
fn hidden_center_rejected() {
    let tape = Tape::new(Law::new(false, 123), 321, 160);
    allocate(&tape, 12, 140, 12, Some(0.55));
}

#[test]
fn no_unobserved_data_in_a_policy() {
    let counts = fixed(0, 7, 280);
    let data = Tape::new(Law::new(false, 123), 321, 160).observe(&counts);
    let mut changed = data;
    for j in 0..SITES {
        if counts[j] == 0 {
            changed[j] = [Cell { r: 1e8, p: 1. }; 18];
        }
    }
    for s in 0..6 {
        assert_eq!(policy(s, &counts, &data), policy(s, &counts, &changed));
    }
}

#[test]
fn explicit_priority_at_near_ties() {
    let mut scores = [0.; SITES];
    let winner = planner::choose(&scores, 12);
    let second = (winner + 1) % SITES;
    scores[second] = 5e-11;
    assert_eq!(planner::choose(&scores, 12), winner);
    scores[second] = 2e-10;
    assert_eq!(planner::choose(&scores, 12), second);
}
