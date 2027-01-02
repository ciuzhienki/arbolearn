//! Exercise cases where a stable value can conceal a changing action or a later update.

use super::{Error, Mdp, Rule, compare, step};

pub(super) fn check() -> Result<(), Error> {
    let terminal = vec![vec![], vec![]];
    // A delayed reward eventually changes the first action without changing its state's value.
    let delay = Mdp::new(
        0,
        vec![
            vec![step(1, 0.), step(3, 1.)],
            vec![step(2, 0.), vec![]],
            vec![step(3, 1.), vec![]],
            terminal.clone(),
        ],
    )?;
    for (limit, action) in [(1, 1), (2, 0), (3, 0), (90, 0)] {
        let result = compare(&delay, 1., 0., limit)?;
        assert_eq!(result.sweeps, limit.min(2));
        assert_eq!(result.actions[0], Some(action));
        assert_eq!(result.residual, f64::from(limit == 1));
    }
    let immediate = compare(&delay, 1., 1., 3)?;
    assert_eq!((immediate.sweeps, immediate.residual), (0, 1.));
    let mut minus = step(4, -0.);
    minus[0].discount = 0.;
    let signed = Mdp::new(
        0,
        vec![
            vec![step(1, -0.), vec![]],
            vec![minus, vec![]],
            vec![step(3, 0.), vec![]],
            vec![step(4, 1.), vec![]],
            terminal,
        ],
    )?;
    let result = compare(&signed, 1., 0., 4)?;
    assert_eq!(result.values[0].to_bits(), (-0_f64).to_bits());
    let overflow = Mdp::new(0, vec![vec![step(0, f64::MAX)], vec![step(1, 0.)]])?;
    for limit in [1, 2] {
        assert_eq!(compare(&overflow, 1., 0., limit), Err(Error::NonFinite));
    }
    for (gamma, tolerance, limit) in [(f64::NAN, 0., 1), (1., -1., 2), (1., 0., 0)] {
        assert_eq!(
            compare(&delay, gamma, tolerance, limit),
            Err(Error::Iteration)
        );
    }
    // Same successor across actions and outcomes. A positive discount can become zero after multiplication.
    let mut tiny = step(3, -0.);
    tiny[0].discount = f64::from_bits(1);
    let duplicate = Mdp::new(
        0,
        vec![
            vec![
                vec![
                    super::Branch::new(0.25, 1, -1.),
                    super::Branch::new(0.75, 1, 1.),
                ],
                step(1, 0.),
            ],
            vec![step(2, 0.), tiny],
            vec![step(3, 0.), step(3, 0.)],
            vec![step(3, 0.25), step(3, -0.25)],
        ],
    )?;
    for game in [&duplicate, &delay, &signed] {
        for gamma in [0., 0.5, 0.95, 1.] {
            for h in [1, 2, 3, 4, 17, 80] {
                compare(game, gamma, 0., h)?;
                for rule in [Rule::Visits, Rule::Boltzmann(0.8), Rule::EpsilonGreedy(0.2)] {
                    let a = game.iterate(gamma, 0., h, rule)?;
                    let b = game.screen_rule(gamma, 0., h, rule)?;
                    assert_eq!(a.sweeps, b.sweeps);
                    assert_eq!(a.residual.to_bits(), b.residual.to_bits());
                    assert!(
                        a.policy
                            .source
                            .continuation()
                            .iter()
                            .zip(b.policy.source.continuation())
                            .all(|(x, y)| x.to_bits() == y.to_bits())
                    );
                }
            }
        }
    }
    Ok(())
}
