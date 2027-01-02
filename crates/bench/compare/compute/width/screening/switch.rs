//! Additional hostile workload after confirmation. See README.md for the build.
//! Every second update swaps the leading action in almost every row.

use base::rl::mdp::{Branch, Mdp, Solution};
use std::{hint::black_box, time::Instant};

fn elapsed(run: impl Fn() -> Solution) -> u128 {
    let start = Instant::now();
    drop(black_box(run()));
    start.elapsed().as_nanos()
}

fn main() {
    println!("width\tgamma\ttrial\tdense_ns\tscreened_ns");
    for (width, gamma) in [(4, 1.), (4, 0.999), (16, 1.), (4, 0.9)] {
        let jump = |next, reward| vec![Branch::new(1., next, reward)];
        let mut rows = vec![vec![jump(0, -3.); width]; 128];
        rows[0][0] = jump(1, 1.);
        rows[1][0] = jump(0, -1.);
        for row in &mut rows[2..] {
            row[0] = jump(0, 0.25);
            row[1] = jump(1, 0.75);
        }
        let model = Mdp::new(0, rows).unwrap();
        let dense = || model.value_iteration(gamma, 0., 256).unwrap();
        let screened = || model.screened_value_iteration(gamma, 0., 256).unwrap();
        let a = dense();
        let b = screened();
        assert_eq!(a.sweeps, 256);
        assert_eq!(a.sweeps, b.sweeps);
        assert_eq!(a.residual.to_bits(), b.residual.to_bits());
        assert_eq!(a.actions, b.actions);
        for (&x, &y) in a.values.iter().zip(&b.values) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        if gamma >= 0.999 {
            assert_eq!(a.actions[2], Some(1));
            let prev = model.screened_value_iteration(gamma, 0., 255).unwrap();
            assert_eq!(prev.actions[2], Some(0));
        }
        for trial in 0..40 {
            let (left, right) = if trial % 2 == 0 {
                let a = elapsed(dense);
                let b = elapsed(screened) + elapsed(screened);
                (a + elapsed(dense), b)
            } else {
                let b = elapsed(screened);
                let a = elapsed(dense);
                (a + elapsed(dense), b + elapsed(screened))
            };
            println!("{width}\t{gamma}\t{trial}\t{left}\t{right}");
        }
    }
}
