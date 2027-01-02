use super::*;

fn row(events: &[u8]) -> Row {
    let mut r = Row::default();
    for &x in events {
        r.add(x);
    }
    r
}

#[test]
fn closure_and_singular_solver() {
    let cycle = [row(&[1]), row(&[0])];
    assert!(solve(&cycle, 1, &[0, 0]).is_none());
    assert!(solve(&[row(&[0])], 1, &[0]).is_none());
    let x = fit(1, &[0, 1], None, true, true, |s, _| 1 - s as u8);
    assert_eq!((x.missing, x.solves, x.trace.len()), (2, 0, 12));
    assert_eq!(x.repaired, x.shortest);
}

#[test]
fn wait_cost_and_rare_failure() {
    let moving = row(&[0, 1]);
    let v = solve(std::slice::from_ref(&moving), 1, &[0]).unwrap();
    assert_eq!(v[0], 2. * (1. + 99. / 16.));
    assert_eq!(moving.value(&v, 0), v[0]);
    assert!(row(&[0, 0]).value(&v, 0).is_infinite());
    assert_eq!(row(&[0; 8]).cost, 1. + 99. / 100.);
    assert_eq!(row(&[64, 0, 0, 0, 0, 0, 0, 0]).cost, 1. + 99. * 0.2);
}

#[test]
fn prefer_uncovered_states_and_pay_for_every_reveal() {
    let mut counts = [0; 4];
    let mut draw = |i: usize, t: usize| {
        assert_eq!(counts[i], t);
        counts[i] += 1;
        if i < 2 {
            2
        } else if t == 2 {
            0
        } else {
            1
        }
    };
    let x = fit(2, &[0, 1, 2, 3], Some(2), true, true, &mut draw);
    assert_eq!(counts, [3, 2, 3, 2]);
    assert_eq!(x.trace, [2, 0]);
    assert_eq!(x.missing, 0);
    assert!(x.solves > 0);
}

#[test]
fn first_route_stops_before_unpaid_hazard() {
    let x = fit(2, &[0, 1], None, true, true, |_, i| {
        assert!(i < 2);
        1
    });
    assert!(x.trace.is_empty());
    assert_eq!(x.shortest, [0]);
}
