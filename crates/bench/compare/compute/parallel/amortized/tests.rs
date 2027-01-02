use super::*;

fn tiny(x: i64, y: i64) -> Plan {
    let row = [
        3, 2, x, y, 6, 3, 2, 4, 1, 1, 5, 2, 1, 5, 1, 2, 4, 2, 1, 6, 3, 2,
    ];
    Plan::read(&mut row.into_iter())
}

#[test]
fn checked_prices_match_their_known_points() {
    let plan = tiny(3, 3);
    let f = price::Features::new(&plan);
    // M=(8,6), R=17, p=(5/8,1/2).
    assert_eq!(f.predict(price::H, 0), [340, 363]);
    assert_eq!(f.predict(price::H, 0), f.predict(price::G, 4 * 81));
    assert_eq!(f.predict(price::H, 0), f.predict(price::P, 91));
    assert_eq!(f.predict(price::F, 0), [0, 0]);
    assert_eq!(f.predict(price::F, 364), [544, 725]);
}

#[test]
fn every_paid_method_preserves_the_tied_plan() {
    for x in 0..=5 {
        for y in 0..=5 {
            let plan = tiny(x, y);
            let expected = exact(&plan);
            let zero = run(&plan, 2, 0);
            for method in 0..=6 {
                let data = run(&plan, 3 * method + 2, 387);
                assert_eq!(&data[4..7], &expected[4..7]);
                assert_eq!(data[10], 0);
                assert!(data[7] <= zero[7]);
            }
            let (axis, _) = price::choose(&plan, price::AXIS, 0);
            for j in 0..2 {
                let tick = (0..=6 * UNIT)
                    .min_by_key(|&x| {
                        let mut q = [0, 0];
                        q[j] = x;
                        price::dual(&plan, q)
                    })
                    .unwrap();
                assert_eq!(tick, axis[j]);
            }
        }
    }
}

#[test]
fn equal_bound_does_not_certify_the_move() {
    let plan = Plan::read(&mut [2, 1, 1, 2, 1, 1, 1, 1, 1, 1].into_iter());
    let p = [UNIT, 0];
    let zero = search(&plan, p, 0, [[0, 0], p], 0);
    let exact = search(&plan, p, 0, [[0, 0], p], usize::MAX);
    assert_eq!(&zero[4..7], &[1, 3, 1]);
    assert_eq!(&exact[4..7], &[1, 1, 1]);
}
