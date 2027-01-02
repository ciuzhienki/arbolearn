//! Interior prefixes leave root slots and the numerical width intact.

use super::*;
use arbolearn::root::ChanceBackup;
use arbolearn_device::RootPolicy;

#[test]
fn short_and_sparse_children_keep_the_last_root_slot() -> Result<(), Error> {
    let edge = |child, prior, x: f64| {
        Some(Edge {
            child,
            prior,
            reward: vec![x, -x],
            discount: 1.,
        })
    };
    for (rare, last) in [(1, 2), (64, 64)] {
        let mut rows: Vec<_> = (0..5)
            .map(|i| State {
                player: 0,
                chance: i == 2,
                value: if i == 2 { vec![9., -9.] } else { vec![0.; 2] },
                actions: vec![None; 65],
            })
            .collect();
        rows[0].actions[64] = edge(2, 1., 0.);
        rows[1].actions[0] = edge(4, 1., -6.);
        rows[1].actions[64] = edge(3, 1., 0.);
        rows[2].actions[0] = edge(4, 3., 2.);
        rows[2].actions[rare] = edge(4, 1., 10.);
        rows[3].actions[0] = edge(4, 1., 2.);
        rows[3].actions[1] = edge(4, 1., 4.);
        rows[3].actions[last] = edge(4, -0., 12.);
        let table = Table::new(&rows)?;
        let mut roots = [Root::new(0), Root::new(1), Root::new(0)];
        roots[0].budget = Some(2);
        let cfg = Config {
            budget: 5,
            root: Some(RootPolicy::Interior),
            max_depth: Some(2),
            ..config()
        };
        let mut policy = vec![0.; 195];
        policy[64] = 1.;
        policy[65] = 0.25;
        policy[129] = 0.75;
        policy[194] = 1.;
        for mut forest in [
            table.search_forest(&roots, cfg, 1)?,
            table.to_f32()?.search_forest(&roots, cfg, 1)?,
        ] {
            // Only the first root misses an outcome. The last keeps (3 × 2 + 10) / 4 even after slot 64 held positive weight.
            // The middle root visits all three children once, including the zero-prior move, for a mean of six.
            for (chance, x) in [(ChanceBackup::Observed, 2.), (ChanceBackup::Predicted, 9.)] {
                let inner = Rule::Visits.with_chance(chance);
                let targets = forest.targets(inner, Rule::EpsilonGreedy(0.5))?;
                assert_eq!(targets.policy, policy);
                assert_eq!(targets.value, [x, -x, 3., -3., 4., -4.]);
            }
        }
    }
    Ok(())
}

#[test]
fn cancellation_uses_the_table_width() -> Result<(), Error> {
    let tiny = 2f64.powi(-46);
    let mut actions = vec![None; 65];
    actions[0] = terminal([-2. + tiny, 0.]);
    actions[1] = terminal([1., 0.]);
    let cfg = Config {
        budget: 4,
        ..config()
    };
    let mut forest = wide(65, 0, actions, None).search_forest(&[Root::new(0)], cfg, 1)?;
    // Visits split 1 to 2. Multiplying by rounded probabilities loses bits.
    let q = forest.revalue(0, Rule::Visits)?;
    assert_eq!(q.scores[0].to_bits(), (tiny / 3.).to_bits());
    Ok(())
}
