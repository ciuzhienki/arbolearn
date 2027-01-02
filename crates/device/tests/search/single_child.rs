//! Check the recommendation read back from a reused CUDA search.

use arbolearn_device::Error;

#[path = "predictions.rs"]
mod predictions;

#[test]
fn gpu_matches_host_after_cancellation_and_at_the_finite_limits() -> Result<(), Error> {
    for single in [false, true] {
        let (peak, below) = if single {
            (f64::from(f32::MAX), f64::from(f32::MAX.next_down()))
        } else {
            (f64::MAX, f64::MAX.next_down())
        };
        let q = f64::from((-1.0_f32).next_up());
        // The first visit to either branch uses its prediction. Two
        // further visits produce (initial + 2 * payoff) / 3. The last
        // case takes one further visit and overflows a naive midpoint.
        for (initial, payoff, budget, mean) in [
            (2., q, 6, f64::from(f32::EPSILON) / 3.),
            (peak, -0.5 * below, 6, (peak - below) / 3.),
            (peak, -peak, 6, -peak / 3.),
            (peak, 0.5 * peak, 4, 0.75 * peak),
        ] {
            let (table, cfg, roots) = predictions::pair(initial, payoff, budget)?;
            let (cpu, gpu, actions) = if single {
                let model = table.to_f32()?;
                let resident = model.cuda(0);
                let mut search = resident.prepare(&roots, cfg)?;
                (
                    model.search(&roots, cfg)?,
                    search.run()?,
                    search.run_actions()?,
                )
            } else {
                let resident = table.cuda(0);
                let mut search = resident.prepare(&roots, cfg)?;
                (
                    table.search(&roots, cfg)?,
                    search.run()?,
                    search.run_actions()?,
                )
            };
            let expected = if single { f64::from(mean as f32) } else { mean };
            let winner = usize::from(expected < 0.);
            assert_eq!(actions, [0, winner as i64]);
            for rows in [&cpu, &gpu] {
                let [tie, competing] = rows.as_slice() else {
                    unreachable!()
                };
                assert_eq!(tie.visits, [budget / 2; 2]);
                assert_eq!(competing.visits, tie.visits);
                assert_eq!(tie.qvalues, [vec![expected], vec![expected]]);
                assert_eq!(competing.qvalues, [vec![expected], vec![0.]]);
                assert_eq!(tie.action, Some(0));
                assert_eq!(competing.action, Some(winner));
            }
        }
    }
    Ok(())
}
