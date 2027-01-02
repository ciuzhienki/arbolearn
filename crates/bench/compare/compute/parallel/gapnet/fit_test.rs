use super::*;
use crate::{full, lazy, local, penalty, relaxed};

#[test]
fn torus_and_local_rows_match() {
    let board = Board::new(0);
    for h in 0..W {
        let mut entries: [_; W] = array::from_fn(|j| station(h, j));
        entries.sort_unstable();
        assert!(entries.into_iter().eq(0..W));
        let x = features(&board, 1, h, |a| local(&board, h, a));
        for (j, &l) in x[..W].iter().enumerate() {
            let a = station(h, j);
            assert_eq!(l * 8., local(&board, h, a) as f32);
            for k in 0..W {
                assert_eq!(
                    board.gain(1, h, k, a) + penalty(h, a),
                    board.gain(1, a ^ 4, k, a)
                );
            }
        }
    }
}

#[test]
fn reachable_bound() {
    for seed in [0, u32::MAX] {
        let board = Board::new(seed);
        let needed = array::from_fn(|h| h % 3 != 1);
        let (solution, n) = lazy(&board, &needed);
        let mut upper = [[0.; W]; W];
        relaxed(&board, &needed, &mut upper);
        let count = 6144 + 32 * needed.iter().filter(|&&v| v).count();
        assert!((count..=32 * count).contains(&n));
        let roots: Vec<_> = (0..1024).filter(|r| needed[r % 32]).collect();
        for (q, r) in full(&board, &roots).iter().zip(roots) {
            for (a, &v) in q.iter().enumerate() {
                let exact = solution[(r % 32) * 32 + a];
                assert_eq!(f64::from(exact + board.gain(0, r / 32, r % 32, a)), v);
                assert!(upper[r % 32][a] >= f64::from(exact));
            }
        }
    }
}

#[test]
fn gradient_and_shift() {
    let mut net = Net::initial();
    let mut e = Example {
        x: [0.125; I],
        offsets: [3, 28],
        target: [0.2, 0.6],
    };
    for gap in [false, true] {
        let mut g = vec![0.; PARAMETERS];
        let base = net.backward(&e, gap, &mut g);
        if gap {
            assert_eq!(g[BIAS + 3], -g[BIAS + 28]);
            e.target = e.target.map(|x| x + 1.);
            let shifted = net.backward(&e, gap, &mut vec![0.; PARAMETERS]);
            assert!((base - shifted).abs() < 1e-6);
            e.target = [0.2, 0.6];
        }
        let active = net.hidden(&e.x).iter().position(|z| *z > 0.01).unwrap();
        for i in [
            active,
            I * H + active,
            HEAD + 3 * H + active,
            BIAS + 28,
            BIAS + 5,
        ] {
            let original = net.0[i];
            let mut val = |delta: f32| {
                net.0[i] = original + delta;
                net.backward(&e, gap, &mut vec![0.; PARAMETERS])
            };
            let slope = (val(0.001) - val(-0.001)) / 0.002;
            net.0[i] = original;
            assert!((slope - f64::from(g[i])).abs() < 1e-4);
        }
    }
}
