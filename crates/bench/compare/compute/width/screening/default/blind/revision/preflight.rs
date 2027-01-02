//! Untimed checks for the revised entry rule. Compile against the candidate.
//! The public API exposes the results. It cannot certify actual cache allocation.

use base::rl::mdp::{Branch, Error, Mdp};

fn law(start: usize, reward: f64, discount: f64) -> Vec<Branch> {
    [(start, 0.25), (start + 1, 0.75)]
        .map(|(next, probability)| Branch {
            next,
            probability,
            reward,
            discount,
        })
        .to_vec()
}

fn main() {
    // Every legal action has two distinct destinations. All three rows use [1, 3), so n = 3, D = 0, L = 2. At t = 11 and t = 12 the leaders omit 15 actions each, above the joint requirement of eight.
    // Changes are nonpositive, and a closed edge sets the floor to zero.
    let mut first = vec![law(1, -128., 1.); 6];
    first[0] = law(1, -0., 0.);
    first[1] = law(1, 14., 1.);
    let mut drift = vec![law(1, -128., 1.); 6];
    drift[0] = law(1, -1., 1.);
    let tie = Mdp::new(0, vec![first, drift.clone(), drift]).unwrap();

    // The large losing return crosses the finite range while the maximum remains representable. Screening must reopen as the radius increases.
    let mut row = vec![law(0, -f64::MAX / 16., 1.); 6];
    row[1] = law(0, -f64::MAX / 256., 1.);
    let bad = Mdp::new(0, vec![row.clone(), row]).unwrap();

    for solve in [
        Mdp::dense_value_iteration,
        Mdp::value_iteration,
        Mdp::screened_value_iteration,
    ] {
        for t in 12..=16 {
            let result = solve(&tie, 1., 0., t).unwrap();
            assert_eq!(result.sweeps, t);
            assert_eq!(result.residual.to_bits(), 1_f64.to_bits());
            // The tie at t = 14 must reopen action zero immediately.
            // The very next returned continuation exposes its zero sign.
            let a = usize::from(t < 14);
            assert_eq!(result.actions, [Some(a), Some(0), Some(0)]);
            let v = if t <= 14 { 15. - t as f64 } else { -0. };
            assert_eq!(result.values[0].to_bits(), v.to_bits());
            assert_eq!(&result.values[1..], &[-(t as f64); 2]);
        }
        let before = solve(&bad, 1., 0., 239).unwrap();
        assert_eq!(before.sweeps, 239);
        assert_eq!(before.actions, [Some(1), Some(1)]);
        assert_eq!(solve(&bad, 1., 0., 241).unwrap_err(), Error::NonFinite);
    }
}
