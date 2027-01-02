//! A class head and an action-value head both delegate to the same root rule.

use super::*;
use crate::{Dqn, DqnConfig};
use arbolearn::{
    rl::{
        Discrete, Policy,
        control::{EpsilonGreedy, Scorer},
        reanalyze,
    },
    rng::Rng,
    root::Rule,
};

const LAYOUT: [(usize, Objective); 2] = [(1, MeanSquaredError), (2, CrossEntropy)];

fn joint(device: &Device) -> Result<Supervised<Mlp>, Error> {
    let model = learner(device, CrossEntropy)?.model().clone();
    Supervised::with_heads(model, device, &LAYOUT, RATE)
}

#[test]
fn masks_use_action_ids_local_to_the_selected_head() -> TestResult {
    let mut fit = joint(&default_device())?;
    let mut policy = fit.policy(1, Rule::Argmax)?;
    let a = Discrete::new(HARD.0, [0, 1]);
    let b = Discrete::new(SOFT.0, [1, 0]);
    let c = Discrete::new(HARD.0, [0]);
    let extra = Discrete::new(HARD.0, [2]);
    let expected = [vec![-1.5, 0.25], vec![-1.25, 0.5], vec![-1.5]];
    assert_eq!(policy.values(&[&a, &b, &c])?, expected);
    assert_eq!(policy.values(&[&a, &extra]), Err(Error::ActionSlot));
    assert_eq!(fit.policy(0, Rule::Argmax)?.values(&[&c])?, [vec![1.75]]);
    assert_eq!(
        fit.policy(0, Rule::Argmax)?.values(&[&b]),
        Err(Error::ActionSlot)
    );
    assert!(matches!(
        fit.policy(2, Rule::Argmax),
        Err(Error::Dimensions)
    ));
    let scores = policy.scores(&[&a, &b])?;
    assert_eq!(
        scores.last().ok_or(Error::Output)?.values,
        [(1, -1.25), (0, 0.5)]
    );
    let decisions = reanalyze(&mut policy, [(1, &a), (2, &b), (3, &c)])?;
    assert_eq!(
        decisions.iter().map(|d| d.action).collect::<Vec<_>>(),
        [1, 0, 0]
    );
    assert!(decisions.iter().all(|d| d.info.probability == 1.));
    fit.update(&[&(HARD.0, [2., 1., 0.])])?;
    assert_ne!(
        fit.policy(1, Rule::Argmax)?.values(&[&a, &b, &c])?,
        expected
    );
    assert_eq!(policy.values(&[&a, &b, &c])?, expected);
    Ok(())
}

#[test]
fn one_head_agrees_with_a_q_snapshot_including_cost_and_rng() -> TestResult {
    let d = default_device();
    let fit = learner(&d, MeanSquaredError)?;
    assert!(matches!(
        fit.policy(1, Rule::Argmax),
        Err(Error::Dimensions)
    ));
    let agent = Dqn::new(fit.model().clone(), &d, DqnConfig::default())?;
    let rule = EpsilonGreedy::new(0.25)?;
    let mut direct = fit.policy(0, rule)?;
    let mut q = agent.policy(rule);
    let rows = [
        Discrete::new(HARD.0, [2, 0]),
        Discrete::new(SOFT.0, [0, 2, 1]),
    ];
    let (mut first, mut second) = (Rng::new(23), Rng::new(23));
    for row in rows.iter().cycle().take(36) {
        assert_eq!(
            direct.act_with_cost(row, &mut first)?,
            q.act_with_cost(row, &mut second)?
        );
    }
    assert_eq!(first.next_u64(), second.next_u64());
    Ok(())
}

#[cfg(all(feature = "cuda-graph", not(feature = "cpu"), not(feature = "fusion")))]
#[test]
fn capture_preserves_a_nonzero_action_offset_and_short_batches() -> TestResult {
    use crate::PrepareCudaGraph;
    let fit = joint(&Device::cuda(0))?;
    let policy = fit.policy(1, Rule::Argmax)?;
    let a = Discrete::new(HARD.0, [0, 1]);
    let b = Discrete::new(SOFT.0, [1, 0]);
    let expected = policy.values(&[&a, &b, &a])?;
    let frozen = policy.prepare_cuda_graph(0, 2)?;
    assert_eq!(frozen.values(&[&a, &b, &a])?, expected);
    Ok(())
}
