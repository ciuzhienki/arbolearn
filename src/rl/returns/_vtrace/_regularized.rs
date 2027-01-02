//! Direct enumeration of state values, separately from action returns.

use super::*;
use crate::rl::{
    Discrete, End, Step,
    control::{ActionPrior, QTable, Scores, ValuePolicy},
    returns::reanalyze_returns,
};
use crate::root::{PriorUpdate, PriorValue};
use crate::utility::ZeroSum;

type Obs = Discrete<usize, usize>;

fn update() -> PriorUpdate {
    PriorUpdate::new(3_f64.ln()).with_value(PriorValue::Soft)
}

fn weights(_: &Obs, action: &usize) -> f64 {
    match action {
        0 => 3.,
        1 => 1.,
        _ => 0.,
    }
}

fn row(action: usize, behavior: f64, reward: f64) -> Transition<Obs, usize, f64, f64> {
    Transition {
        observation: Discrete::new(0, [1, 0, 2]),
        action,
        info: behavior,
        next: Step::terminal(Discrete::new(9, []), reward),
    }
}

fn policy() -> QTable<usize, usize> {
    let mut q = QTable::default();
    q.set(0, 1, 1.).unwrap();
    q.set(0, 2, 1e50).unwrap();
    q
}

fn check(x: f64, expected: f64) {
    assert!((x - expected).abs() < 1e-13, "{x} vs {expected}");
}

#[test]
fn state_and_action_targets_charge_different_decisions() {
    let q = policy();
    let rule = ActionPrior::new(update(), weights);
    let rows = [
        row(0, 0.5, 0.),
        row(1, 0.5, 1.),
        row(1, 1., 1.),
        row(2, 1., 7.),
    ];
    let v = 1.5_f64.ln() / 3_f64.ln();
    let cost = 0.5 - v;
    let mut actor = ValuePolicy::new(&q, rule);
    for n in 0..=4 {
        let config = TraceConfig {
            batch_limit: NonZeroUsize::new(n),
            ..TraceConfig::default()
        };
        let states = reanalyze_vtrace(&rows, &mut q.policy(rule), config, |&b| b).unwrap();
        assert_eq!(
            states,
            reanalyze_vtrace(&rows, &mut actor, config, |&b| b).unwrap()
        );
        let values = states.iter().map(|x| x.target).collect::<Vec<_>>();
        check(values[0], -cost);
        check(values[1], 1. - cost);
        check((values[0] + values[1]) * 0.5, v);
        check(values[2], v + 0.25);
        check(values[3], v);
        check(states[3].advantage, 0.);
        for b in [None, Some(0.5)] {
            let values = reanalyze_returns(&rows, &mut q.policy(rule), config, |_| b).unwrap();
            assert_eq!(values, [0., 1., 1., 7.]);
        }
    }
}

#[test]
fn continue_to_the_next_state_once_and_stop_before_reset() {
    let q = policy();
    let rule = ActionPrior::new(update(), weights);
    let mut rows = [row(0, 0.5, 0.), row(1, 0.5, 1.), row(0, 0.5, 81.)];
    let next = rows[0].observation.clone();
    rows[0].next = Step::new(next.clone(), 2.);
    rows[1].next = Step::new(next, 1.);
    rows[1].next.end = End::Truncated;
    let v = 1.5_f64.ln() / 3_f64.ln();
    let cost = 0.5 - v;
    for lambda in [0., 0.2, 1.] {
        let config = TraceConfig {
            gamma: 0.8,
            lambda,
            ..Default::default()
        };
        let states = reanalyze_vtrace(&rows, &mut q.policy(rule), config, |&b| b).unwrap();
        let tail = 1. + 0.8 * v;
        check(states[1].target, tail - cost);
        check(states[2].target, 81. - cost);
        check(
            states[0].target,
            2. - cost + 0.8 * (v + lambda * (tail - cost - v)),
        );
        for (b, c) in [(None, 0.5), (Some(0.5), 1.)] {
            let actions = reanalyze_returns(&rows, &mut q.policy(rule), config, |_| b).unwrap();
            check(actions[1], tail);
            check(actions[0], 2. + 0.8 * (v + lambda * c * (tail - 1.)));
        }
    }
}

#[test]
fn fitted_state_traces_charge_only_current_actions_and_reuse_cutoff_values() {
    let q = policy();
    let rule = ActionPrior::new(update(), weights);
    let mut rows = [row(0, 1., 0.), row(1, 1., 1.), row(0, 1., 81.)];
    rows[0].next = Step::new(rows[1].observation.clone(), 2.);
    rows[1].next = Step::new(rows[1].observation.clone(), 1.);
    rows[1].next.end = End::Truncated;
    let mut fit = crate::rl::returns::ReturnFit::new(NonZeroUsize::new(2).unwrap());
    let cold = fit.freeze();
    let samples = cold
        .reanalyze_vtrace_forecasts(&rows, &mut q.policy(rule), 0.8, 0, None, |&p| p)
        .unwrap();
    let sample = samples.into_iter().next().unwrap();
    let config = TraceConfig {
        gamma: 0.8,
        lambda: 0.5,
        ..Default::default()
    };
    let expected = reanalyze_vtrace(&rows, &mut q.policy(rule), config, |&p| p).unwrap();
    fit.observe(sample, expected[0].target).unwrap();
    let plan = fit.freeze();
    check(plan.lambda(NonZeroUsize::MIN).weight(), 0.5);
    let mut actor = ValuePolicy::new(&q, rule);
    let states = plan
        .reanalyze_vtrace(&rows, &mut actor, 0.8, 0, Some(NonZeroUsize::MIN), |&p| p)
        .unwrap();
    for (label, want) in states.iter().zip(expected) {
        check(label.target, want.target);
        check(label.advantage, want.advantage);
    }
}

#[test]
fn capped_selector_prices_a_constant_critic_and_keeps_small_advantages() {
    let q = policy();
    let huge = 2f64.powi(54);
    let critic = QTable::new(huge).unwrap();
    for cap in [0., 0.03, 0.1, 2.] {
        let rule = ActionPrior::new(update().with_max_kl(cap), weights);
        let labels = q
            .targets_with(&row(1, 0.01, huge).observation, rule)
            .unwrap();
        let p = labels.policy[0].1;
        let kl = p * (p / 0.25).ln() + (1. - p) * ((1. - p) / 0.75).ln();
        let cost = kl / 3_f64.ln();
        let limit = cap.min(0.5 * 3_f64.ln() - 1.5_f64.ln());
        // The solver approaches the constraint from its feasible side.
        assert!(kl <= limit + 1e-15 && limit - kl < 1e-10);
        let mut pair = ValuePolicy::new(&q, rule).with_critic(&critic);
        // A tiny behavior probability keeps the clipped ratio at one.
        let states = reanalyze_vtrace(
            &[row(1, 0.01, huge)],
            &mut pair,
            TraceConfig::default(),
            |&b| b,
        )
        .unwrap();
        assert_eq!(states[0].target, huge);
        check(states[0].advantage, -cost);
    }
}

#[test]
fn transfers_flip_with_the_acting_player_and_preserve_zero_sum() {
    let obs = |p| Discrete::new(p, [0, 1]);
    let score = |rows: &[&Obs]| {
        Ok::<_, ()>(
            rows.iter()
                .map(|o| Scores {
                    player: o.state as u8,
                    values: vec![
                        (0, ZeroSum(0.)),
                        (1, ZeroSum(if o.state == 0 { 1. } else { -1. })),
                    ],
                })
                .collect::<Vec<_>>(),
        )
    };
    let mut actor = ValuePolicy::new(score, update().with_value(PriorValue::Transfer));
    let rows = [0, 1].map(|player| Transition {
        observation: obs(player),
        action: 1,
        info: (),
        next: Step::terminal(obs(9), ZeroSum(0.)),
    });
    let trace = reanalyze_vtrace(&rows, &mut actor, TraceConfig::default(), |_| 0.75).unwrap();
    check(trace[0].target.0, 2_f64.ln() / 3_f64.ln() - 0.75);
    check(trace[1].target.0, -trace[0].target.0);
}

#[test]
fn materialized_edges_charge_only_the_accepted_branch() {
    let price = |p, amt, twice| PolicyCost::from_units(p, PriorValue::Soft, amt, twice).unwrap();
    let r = VTrace {
        value: 2.,
        target: 0.25,
        behavior: 0.5,
    };
    let e = Backup {
        reward: 6.,
        discount: 1.,
    };
    let c = price(0, 0.5, false);
    assert_eq!(
        r.edge_with_cost(e, c).unwrap(),
        Backup {
            reward: 3.75,
            discount: 0.5
        }
    );
    let delta = r.advantage_edge_with_cost(e, 0.5, 8., c).unwrap();
    assert_eq!(
        delta,
        Backup {
            reward: 3.75,
            discount: 0.25
        }
    );
    // Rounding (0.5 * 0.3 - 0.5) before scaling by 0.1 loses a bit.
    let row = VTrace {
        value: 0.,
        target: 0.1,
        behavior: 1.,
    };
    let raw = Backup {
        reward: 0.,
        discount: 0.5,
    };
    assert_eq!(
        row.advantage_edge_with_cost(raw, 1., 0.3, c)
            .unwrap()
            .reward,
        -0.035
    );
    let bad = price(1, 1., false);
    assert_eq!(r.edge_with_cost(e, bad), Err(Error::InvalidCost));
    let ignored = VTrace { target: 0., ..r };
    assert_eq!(ignored.edge_with_cost(e, bad).unwrap().reward, 2.);
    assert_eq!(
        ignored
            .advantage_edge_with_cost(e, 1., f64::NAN, bad)
            .unwrap()
            .reward,
        0.
    );
    let m = f64::MAX;
    let step = Backup {
        reward: m,
        discount: 1.,
    };
    let half = price(0, m, true);
    let on = VTrace::on_policy(0.);
    assert_eq!(on.edge_with_cost(step, half).unwrap().reward, -m);
    assert_eq!(
        on.advantage_edge_with_cost(step, 1., m, half)
            .unwrap()
            .reward,
        0.
    );
    let high = VTrace::on_policy(2f64.powi(60));
    assert_eq!(
        high.advantage_edge_with_cost(e, 1., high.value, c)
            .unwrap()
            .reward,
        5.5
    );
    // The small reward survives cancellation of the successor and cost.
    assert_eq!(
        on.advantage_edge_with_cost(e, 1., high.value, price(0, high.value, false))
            .unwrap()
            .reward,
        6.
    );
}

#[test]
fn charged_advantage_centers_before_scaling_the_residual() {
    let e = f64::EPSILON;
    let m = 2_f64.powi(104);
    let current = VTrace {
        value: m,
        target: 0.1,
        behavior: 1.,
    };
    let step = Backup {
        reward: m,
        discount: 1. - e,
    };
    let cost = PolicyCost::from_units(0, PriorValue::Soft, m, false).unwrap();
    let edge = current
        .advantage_edge_with_cost(step, 1., m * (1. + e), cost)
        .unwrap();
    // Reward cancels the baseline. The bootstrap minus the charge is m * ((1 - e) * (1 + e) - 1) = -1 before importance weighting.
    assert_eq!(edge.reward, -0.1);
    assert_eq!(edge.discount, 0.1 * (1. - e));
}

#[test]
fn charged_advantage_keeps_the_low_word_of_a_subnormal_discount_product() {
    let e = f64::EPSILON;
    let step = Backup {
        reward: 0.,
        discount: f64::MIN_POSITIVE * (0.5 + e),
    };
    let child = 2_f64.powi(1023) * (1. - 2. * e);
    let cost = PolicyCost::from_units(0, PriorValue::Soft, 1., false).unwrap();
    let edge = VTrace::on_policy(0.)
        .advantage_edge_with_cost(step, 1., child, cost)
        .unwrap();
    // The discount is 2^-1023 * (1 + 2e). The product 1 - 4e² rounds to one before the charge can expose its residual.
    assert_eq!(edge.reward, -4. * e * e);
    assert_eq!(edge.discount, step.discount);

    // Moving the charge into the baseline has the same effect, also when clipping makes a normal task discount subnormal.
    for ratio in [1., 0.5] {
        let current = VTrace {
            value: 1. / ratio,
            target: ratio,
            behavior: 1.,
        };
        let raw = Backup {
            discount: step.discount / ratio,
            ..step
        };
        assert_eq!(current.advantage_edge(raw, 1., child).unwrap(), edge);
    }
}
