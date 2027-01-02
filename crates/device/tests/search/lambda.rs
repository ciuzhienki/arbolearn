//! The first visit combines a corrected reward and a discounted prediction.

use arbolearn::{rl::returns::Lambda, utility::Backup};
use arbolearn_device::{
    Config, Edge, Error, Outcome, Root, RootPolicy, Rule, State, Table, Transform,
};

fn config(trace_decay: f64) -> Config {
    Config {
        budget: 2,
        max_depth: Some(2),
        rule: Rule::Tracking,
        root: Some(RootPolicy::Halving { candidates: 2 }),
        transform: Transform::Standardized,
        gumbel_scale: 0.,
        trace_decay,
        ..Config::default()
    }
}

// Match a terminal payoff against a transition to a live decision.
fn rivals<const N: usize>(
    cases: [(f64, Backup<f64>, f64); N],
) -> Result<(Table, [Root; N]), Error> {
    let edge = |child, reward, discount| {
        Some(Edge {
            prior: 1.,
            child,
            reward: vec![reward],
            discount,
        })
    };
    let state = |value, actions| State {
        player: 0,
        chance: false,
        value: vec![value],
        actions,
    };
    let mut states = vec![state(0., vec![None; 2])];
    let roots = cases.map(|(payoff, step, value)| {
        let child = states.len();
        states.push(state(value, vec![edge(0, value, 0.), None]));
        let live = edge(child, step.reward, step.discount);
        states.push(state(payoff, vec![edge(0, payoff, 0.), live]));
        Root::new(child + 1)
    });
    Ok((Table::new(&states)?, roots))
}

#[test]
fn trace_decay_preserves_root_ties_and_small_gains() -> Result<(), Box<dyn std::error::Error>> {
    let gap = 2_f64.powi(-20);
    let cases = [
        (1., 1., 0.),
        (-1., 1., 0.),
        (1., 0.75, 0.),
        (1., 1., gap),
        (1., 1., -gap),
        (1., 0., gap),
    ];
    let steps = cases.map(|(v, discount, gain)| {
        let step = Backup {
            reward: gain - discount * v,
            discount,
        };
        (0., step, v)
    });
    let (table, roots) = rivals(steps)?;
    let narrow = table.to_f32()?;
    #[cfg(feature = "cuda")]
    let (gpu, narrow_gpu) = (table.cuda(0), narrow.cuda(0));
    // With lambda = 0.2, rounding 1 - lambda first leaves a spurious
    // gain of 2^-54 in f64 and 2^-26 in f32. Standardization makes
    // both differences large enough to change the recommendation.
    for trace_decay in [0., f64::EPSILON / 4., 0.1, 0.2, 0.3, 1.] {
        let cfg = config(trace_decay);
        let lambda = Lambda::new(trace_decay)?;
        for ((_, step, v), (_, _, gain)) in steps.into_iter().zip(cases) {
            assert_eq!(lambda.edge(step, v).apply(v), gain);
        }
        let check = |rows: &[Outcome]| {
            assert_eq!(rows.len(), cases.len());
            for (row, (_, _, gain)) in rows.iter().zip(cases) {
                assert_eq!(row.visits, [1, 1]);
                assert_eq!(row.qvalues, [vec![0.], vec![gain]], "lambda={trace_decay}");
                assert_eq!(row.action, Some(usize::from(gain > 0.)));
                if gain == 0. {
                    assert_eq!(row.improved, [0.5, 0.5]);
                }
            }
        };
        check(&table.search(&roots, cfg)?);
        check(&narrow.search(&roots, cfg)?);
        #[cfg(feature = "cuda")]
        {
            check(&gpu.search(&roots, cfg)?);
            check(&narrow_gpu.search(&roots, cfg)?);
        }
    }
    Ok(())
}

#[test]
fn trace_decay_rounds_each_backup_once() -> Result<(), Box<dyn std::error::Error>> {
    // Separate multiplication and addition inflate the corrected reward
    // in the first row and the final action value in the second row.
    let cases = [(0.84, 0.3, 0.6, 0.57), (0.46, 0.1, 0.4, 0.28)];
    let cfg = config(0.5);
    let lambda = Lambda::new(cfg.trace_decay)?;
    let (table, roots) = rivals(cases.map(|(payoff, reward, v, corrected)| {
        let step = Backup {
            reward,
            discount: 0.9,
        };
        let edge = lambda.edge(step, v);
        assert_eq!(edge.reward, corrected);
        assert_eq!(edge.apply(v), payoff);
        (payoff, step, v)
    }))?;
    let check = |rows: &[Outcome]| {
        assert_eq!(rows.len(), cases.len());
        for (row, (payoff, ..)) in rows.iter().zip(cases) {
            assert_eq!(row.visits, [1, 1]);
            assert_eq!(row.qvalues, [vec![payoff], vec![payoff]]);
            assert_eq!(row.improved, [0.5, 0.5]);
            assert_eq!(row.action, Some(0));
        }
    };
    check(&table.search(&roots, cfg)?);
    #[cfg(feature = "cuda")]
    check(&table.cuda(0).search(&roots, cfg)?);
    Ok(())
}
