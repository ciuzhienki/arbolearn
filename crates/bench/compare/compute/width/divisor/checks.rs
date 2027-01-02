use arbolearn::{
    alloc::Touched,
    quotients::{
        Method::{Mode, Webster},
        pick,
    },
};
fn arm(edge: usize, prior: f64, count: u64) -> Touched<u64> {
    Touched {
        edge,
        prior,
        count,
        q: 0.,
    }
}

#[test]
fn both_directions_of_desirable_exploration() {
    let chosen = [arm(0, 0.53, 1), arm(1, 0.28, 1)];
    let tail = Some((2, 0.19));
    assert_eq!(pick(Webster, &chosen, tail, 0., 1.), Some(2));
    assert_eq!(pick(Mode, &chosen, tail, 0., 1.), Some(0));
    assert_eq!(
        pick(Webster, &[arm(0, 0.64, 2)], Some((1, 0.12)), 0., 1.),
        Some(0)
    );
}

#[test]
fn two_actions_and_ties() {
    let a = arm(0, 0.7, 1);
    let other = Some((1, 0.3));
    assert_eq!(pick(Webster, &[a], other, 0., 1.), Some(1));
    assert_eq!(pick(Mode, &[a], other, 0., 1.), Some(0));
    for p in 1..20 {
        for x in 0..18 {
            for y in 0..18 {
                let rows = [arm(2, f64::from(p), x), arm(1, f64::from(20 - p), y)];
                let n = (x + y + 1) as i32;
                let left = p * n - 20 * x as i32;
                let right = (20 - p) * n - 20 * y as i32;
                let t = if left > right { 2 } else { 1 };
                assert_eq!(pick(Webster, &rows, None, 0., 1.), Some(t));
            }
        }
    }
}

#[test]
fn support_and_order() {
    for m in [Webster, Mode] {
        assert_eq!(pick(m, &[arm(1, 0., 4)], Some((3, 0.)), 0., 1.), None);
        assert_eq!(pick(m, &[arm(1, 0., 4)], Some((3, 0.01)), 0., 1.), Some(3));
        assert_eq!(
            pick(m, &[arm(2, 0.5, 1), arm(1, 0.5, 1)], None, 0., 1.),
            Some(1)
        );
    }
}

#[test]
fn scale_and_zero_mass() {
    for method in [Webster, Mode] {
        let mut arms = [arm(3, 1., u64::MAX), arm(1, 1., 0), arm(0, 0., 0)];
        arms[0].q = f64::MAX;
        arms[1].q = -f64::MAX;
        arms[2].q = f64::MAX;
        assert_eq!(pick(method, &arms, None, 0., 1.), Some(3));
        assert_eq!(pick(method, &arms, None, 0., 0.), Some(1));
        arms[1].prior = 0.;
        assert_eq!(pick(method, &arms, None, 0., 0.), Some(3));
        assert_eq!(pick(method, &[], None, 0., 1.), None);
    }
}

#[test]
fn original_small_integer_objectives() {
    for method in [Webster, Mode] {
        let mut arms = [arm(0, 4., 0), arm(1, 3., 0), arm(2, 1., 0)];
        let cost = |[x, y, z]: [u64; 3]| -> (u64, u64) {
            if method == Webster {
                return (3 * x * x + 4 * y * y + 12 * z * z, 1);
            }
            let fact = |n| (1..=n).product::<u64>();
            (
                fact(x) * fact(y) * fact(z),
                4_u64.pow(x as u32) * 3_u64.pow(y as u32),
            )
        };
        for n in 1..=8 {
            let edge = pick(method, &arms, None, 0., 1.).unwrap();
            arms[edge].count += 1;
            let (left, right) = cost(arms.map(|t| t.count));
            for x in 0..=n {
                for y in 0..=n - x {
                    let (a, b) = cost([x, y, n - x - y]);
                    assert!(left * b <= right * a);
                }
            }
        }
    }
}
