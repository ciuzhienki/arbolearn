//! Check the entire output on every tick, including the slot chosen on ties.
pub mod inputs;
pub mod oracle;
pub mod score;
pub mod service;

use inputs::{Pattern::*, generate};
use score::{Best, Three};
use service::{
    Method::{self, *},
    Service, Snapshot,
};

const MODES: [Method; 4] = [Scan, Blocks, Rows, Changes];

fn check<const MATCH: bool>(width: usize, n: usize) {
    let (d, p, mut a) = generate(0x851e_fa04, n, width);
    let n = a.input.len() / width;
    let mut three = vec![Three::default(); n];
    let mut one = vec![Best::default(); n];
    let mut first = oracle::solve::<MATCH>(&d, &p, &a.input, width);
    let mut solvers = MODES.map(|method| {
        let snap = Snapshot::new(width, &a.input).unwrap();
        let x = Service::<Three, MATCH>::new(&d, &p, snap, method, &mut three).unwrap();
        let y = Service::<Best, MATCH>::new(&d, &p, snap, method, &mut one).unwrap();
        assert_eq!(first, three);
        assert!(one.iter().zip(&first).all(|(v, w)| v.0 == w.best));
        let cached = matches!(method, Rows | Changes);
        assert_eq!(
            x.storage(),
            4 * n + if cached { n * (20 + width) } else { 0 }
        );
        assert_eq!(y.storage(), if cached { n * (2 + width) } else { 0 });
        (x, y)
    });
    for feed in [
        Same, Single, Dense, Several, Single, Cluster, Same, Dense, Single,
    ] {
        let before = a.input.clone();
        a.advance(feed);
        let mut changed = 0;
        let mut full = 0;
        let mut reused = 0;
        for (old, new) in before.chunks_exact(width).zip(a.input.chunks_exact(width)) {
            let k = old.iter().zip(new).filter(|(a, b)| a != b).count();
            changed += k;
            full += usize::from(2 * k >= width);
            reused += usize::from(k == 0);
        }
        assert_eq!(
            changed,
            match feed {
                Same => 0,
                Single | Cluster => n,
                Dense => n * width,
                Several => n * width.div_ceil(8),
            }
        );
        if feed == Cluster {
            assert_eq!(n - reused, n.div_ceil(width));
        }
        let snap = Snapshot::new(width, &a.input).unwrap();
        first = oracle::solve::<MATCH>(&d, &p, &a.input, width);
        for (&method, (x, y)) in MODES.iter().zip(&mut solvers) {
            three.fill(Three::default());
            one.fill(Best::default());
            let tx = x.run(snap, &mut three).unwrap();
            let ty = y.run(snap, &mut one).unwrap();
            assert_eq!(first, three);
            assert!(one.iter().zip(&first).all(|(v, w)| v.0 == w.best));
            assert!(tx.restarted >= ty.restarted);
            for work in [tx, ty] {
                assert_eq!(work.reused + work.patched + work.restarted + work.full, n);
                match method {
                    Scan | Blocks => assert_eq!(work.full, n),
                    Rows => assert_eq!(work.reused, reused),
                    Changes => assert_eq!((work.full, work.reused), (full, reused)),
                }
            }
        }
    }
}

#[test]
fn every_width() {
    for w in 2..=257 {
        check::<true>(w, 3);
        check::<false>(w, 3);
    }
}

#[test]
fn ties_last_slot_and_byte_extremes() {
    let d = [0; 257];
    let p = [8; 257];
    let mut x = [15; 257];
    let mut three = [Three::default()];
    let mut one = [Best::default()];
    for method in MODES {
        x.fill(15);
        let snap = Snapshot::new(257, &x).unwrap();
        let mut all = Service::<Three, true>::new(&d, &p, snap, method, &mut three).unwrap();
        let mut max = Service::<Best, true>::new(&d, &p, snap, method, &mut one).unwrap();
        assert_eq!(three[0].prior_loss, 30840);
        for k in (0..257).rev() {
            x[k] = 0;
            let snap = Snapshot::new(257, &x).unwrap();
            all.run(snap, &mut three).unwrap();
            max.run(snap, &mut one).unwrap();
            assert_eq!(511 - (one[0].0 & 511), k as u16);
            assert_eq!(three[0].best, one[0].0);
            assert_eq!(three[..], oracle::solve::<true>(&d, &p, &x, 257));
        }
        assert_eq!(three[0].forward_mass, 257 * 8 * 32768);
    }
}

#[test]
fn repaired_winner_and_static_loss() {
    let d = [5, 0, 0, 0, 0, 0, 0, 0, 0];
    let p = [8, 1, 1, 1, 1, 1, 1, 1, 1];
    let mut x = [4, 0, 2, 2, 2, 2, 2, 2, 2];
    let mut ans = [Three::default()];
    let mut solver =
        Service::<Three, true>::new(&d, &p, Snapshot::new(9, &x).unwrap(), Changes, &mut ans)
            .unwrap();
    for (slot, new, fail) in [(0, 6, 0), (0, 10, 1), (2, 0, 0), (1, 15, 1), (1, 0, 0)] {
        x[slot] = new;
        let stats = solver.run(Snapshot::new(9, &x).unwrap(), &mut ans).unwrap();
        assert_eq!(stats.restarted, fail);
        assert_eq!(ans[..], oracle::solve::<true>(&d, &p, &x, 9));
    }
    x[0] = 5;
    x[1] = 14;
    let stats = solver.run(Snapshot::new(9, &x).unwrap(), &mut ans).unwrap();
    assert_eq!(stats.patched, 1);
    assert_eq!(ans[..], oracle::solve::<true>(&d, &p, &x, 9));
}

#[test]
fn invalid_inputs_are_atomic() {
    for (w, x) in [
        (0, &[1][..]),
        (1, &[2]),
        (2, &[]),
        (2, &[1]),
        (2, &[1, 16]),
        (258, &[1; 258]),
        (2, &[1; 8194]),
    ] {
        assert!(Snapshot::new(w, x).is_err());
    }
    let snap = Snapshot::new(2, &[0; 4]).unwrap();
    for method in MODES {
        let mut ans = [Best::default(); 2];
        for (d, p) in [
            (&[1][..], &[1; 4][..]),
            (&[0; 4], &[1; 3]),
            (&[0; 4], &[9; 4]),
            (&[0; 4], &[0; 4]),
            (&[16; 4], &[1; 4]),
        ] {
            assert!(Service::<Best, true>::new(d, p, snap, method, &mut ans).is_err());
        }
        let mut solver =
            Service::<Best, true>::new(&[0; 4], &[1; 4], snap, method, &mut ans).unwrap();
        let saved = ans;
        for bad in [
            Snapshot::new(4, &[9; 4]).unwrap(),
            Snapshot::new(2, &[6; 2]).unwrap(),
        ] {
            assert!(solver.run(bad, &mut ans).is_err());
            assert_eq!(ans, saved);
        }
        assert!(solver.run(snap, &mut ans[..1]).is_err());
        solver.run(snap, &mut ans).unwrap();
        assert_eq!(ans, saved);
    }
}

#[test]
fn cluster_spans_rows() {
    for (n, w) in [(29, 7), (26, 8), (32, 17)] {
        check::<true>(w, n);
        check::<false>(w, n);
    }
}

#[test]
fn bottleneck_bounds_and_error_recovery() {
    let d = [3; 257];
    let p = [1; 257];
    let mut x = [15; 257];
    for method in MODES {
        x.fill(15);
        let mut all = [Three::default()];
        let mut best = [Best::default()];
        let first = Snapshot::new(257, &x).unwrap();
        let mut a = Service::<Three, false>::new(&d, &p, first, method, &mut all).unwrap();
        let mut b = Service::<Best, false>::new(&d, &p, first, method, &mut best).unwrap();
        let saved = all;
        assert!(a.run(Snapshot::new(2, &[0; 2]).unwrap(), &mut all).is_err());
        assert_eq!(all, saved);
        for (slot, value) in [
            (256, 1),
            (256, 2),
            (1, 3),
            (1, 15),
            (256, 8),
            (0, 8),
            (255, 0),
        ] {
            x[slot] = value;
            let now = Snapshot::new(257, &x).unwrap();
            a.run(now, &mut all).unwrap();
            b.run(now, &mut best).unwrap();
            assert_eq!(all[..], oracle::solve::<false>(&d, &p, &x, 257));
            assert_eq!(best[0].0, all[0].best);
        }
    }
}
