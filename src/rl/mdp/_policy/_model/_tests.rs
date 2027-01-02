use super::*;
use crate::rl::{
    Step, Transition,
    returns::{Trace, off_policy_returns, vtrace},
};
use crate::root::TrainingTargets;

type Row = Transition<usize, usize>;
type Policy = [[f64; 2]; 3];
const PI: Policy = [[0.75, 0.25], [0.2, 0.8], [0.; 2]];
const MU: Policy = [[0.5, 0.5], [0.4, 0.6], [0.; 2]];
const LEFT: Policy = [[1., 0.], [1., 0.], [0.; 2]];
const RIGHT: Policy = [[0., 1.], [0., 1.], [0.; 2]];
const FOLLOW: [Option<usize>; 3] = [Some(0), Some(0), None];
const VALUES: [f64; 3] = [4.75, -2.5, f64::NAN];

fn cyclic() -> Mdp {
    Mdp::new(
        1,
        vec![
            vec![
                vec![
                    Branch {
                        discount: 0.6,
                        ..Branch::new(0.25, 0, -1.)
                    },
                    Branch {
                        discount: 0.8,
                        ..Branch::new(0.75, 1, 2.)
                    },
                ],
                vec![Branch::new(1., 2, 3.)],
            ],
            vec![
                vec![Branch {
                    discount: 0.75,
                    ..Branch::new(1., 0, 4.)
                }],
                vec![Branch::new(1., 2, -2.)],
            ],
            vec![vec![], vec![]],
        ],
    )
    .unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} != {b}");
}

#[test]
fn frozen_actions_and_outcomes_preserve_the_complete_tree() {
    let task = cyclic();
    for policy in [PI, MU, LEFT, RIGHT] {
        let joined = task.policy_model(&policy).unwrap();
        assert_eq!(joined.start(), task.start());
        assert_eq!(joined.actions(), 1);
        assert_eq!(joined.legal(2).unwrap(), []);
        for gamma in [0., 0.85, 1.] {
            let trace = task
                .vtrace_model(&policy, &policy, &[0.; 3], gamma)
                .unwrap();
            for horizon in [0, 1, 2, 5, 80] {
                let direct = task.evaluate_mixture(&policy, gamma, horizon).unwrap();
                let collapsed = joined.evaluate_policy(&FOLLOW, gamma, horizon).unwrap();
                let on_policy = trace.evaluate_policy(&FOLLOW, 1., horizon).unwrap();
                for (s, &value) in direct.iter().enumerate() {
                    close(value, collapsed[s]);
                    close(value, on_policy[s]);
                }
            }
        }
    }
}

#[test]
fn layer_backup_matches_frozen_policies_and_checks_only_live_continuations() {
    let task = cyclic();
    for gamma in [0., 0.85, 1.] {
        for policy in [PI, MU, LEFT, RIGHT] {
            let mut v = vec![0., 0., f64::NAN];
            for h in 1..=8 {
                v = task.backup_mixture(&policy, gamma, &v).unwrap();
                assert_eq!(v, task.evaluate_mixture(&policy, gamma, h).unwrap());
                assert_eq!(v[2], 0.);
            }
        }
    }
    let backup = |g, values: &[f64]| task.backup_mixture(&PI, g, values);
    for g in [-0.25, 1.25, f64::NAN] {
        assert_eq!(backup(g, &VALUES), Err(Error::Iteration));
    }
    assert_eq!(backup(0.5, &VALUES[..2]), Err(Error::Shape));
    assert_eq!(backup(0.5, &[0.; 4]), Err(Error::Shape));
    for invalid in [f64::NAN, f64::INFINITY] {
        assert_eq!(backup(0.5, &[0., invalid, 0.]), Err(Error::NonFinite));
    }
}

#[test]
fn switching_keeps_action_draws_and_updates_the_continuation_at_every_depth() {
    use crate::root::Rule;
    let task = cyclic();
    let policies = [PI, MU, LEFT];
    let model = task.policy_menu(&policies).unwrap();
    assert_eq!(model.start(), task.start());
    assert_eq!(model.actions(), policies.len());
    assert_eq!(model.legal(0).unwrap(), [0, 1, 2]);
    assert!(model.legal(2).unwrap().is_empty());
    for gamma in [0., 0.85, 1.] {
        let plan = model.countdown(gamma, 12, Rule::GREEDY, None).unwrap();
        let mut next = [0.; 3];
        for (t, layer) in plan.iter().enumerate() {
            let mut v = [0.; 3];
            for state in 0..2 {
                let row = layer.source.at(state).unwrap();
                let mut best = f64::NEG_INFINITY;
                for (slot, q) in row.values {
                    let expected = policies[slot][state]
                        .iter()
                        .enumerate()
                        .map(|(a, p)| p * task.action_value(state, a, gamma, &next).unwrap())
                        .sum();
                    close(q, expected);
                    best = best.max(q);
                }
                v[state] = best;
            }
            for p in policies {
                let held = task.evaluate_mixture(&p, gamma, t + 1).unwrap();
                assert!(v.iter().zip(held).all(|(v, fixed)| *v >= fixed - 1e-12));
            }
            next = v;
        }
    }
}

#[test]
fn policy_slots_preserve_aliases_and_validate_every_row_before_search() {
    let task = cyclic();
    let aliases = task.policy_menu(&[PI, PI]).unwrap();
    assert_eq!(aliases.legal(1).unwrap(), [0, 1]);
    assert_eq!(aliases.outcomes(1, 0), aliases.outcomes(1, 1));
    let none: [Policy; 0] = [];
    assert_eq!(task.policy_menu(&none).unwrap_err(), Error::Shape);
    assert_eq!(
        task.policy_menu(&[&MU[..], &PI[..2]]).unwrap_err(),
        Error::Shape
    );
    for state in [0, 1, 2] {
        let mut bad = PI;
        bad[state][0] = f64::NAN;
        assert_eq!(
            task.policy_menu(&[MU, bad]).unwrap_err(),
            Error::Policy { state }
        );
    }
}

struct Paths<'a> {
    task: &'a Mdp,
    pi: Policy,
    mu: Policy,
    gamma: f64,
    lambda: f64,
}

// Enumerate independent behavior trajectories. Stop on the original environment boundary, even when a correction has zero weight.
impl Paths<'_> {
    fn vtrace(&self, rows: &[Row]) -> f64 {
        if rows.is_empty() {
            return 0.;
        }
        vtrace(
            rows,
            self.gamma,
            self.lambda,
            |r| VTrace {
                value: VALUES[r.observation],
                target: self.pi[r.observation][r.action],
                behavior: self.mu[r.observation][r.action],
            },
            |_, s| VALUES[*s],
        )
        .unwrap()[0]
            .advantage
    }
    fn action_return(&self, rows: &[Row], retrace: bool) -> f64 {
        off_policy_returns(
            rows,
            self.gamma,
            self.lambda,
            |r| {
                let (s, a) = (r.observation, r.action);
                let p = self.pi[s][a];
                if retrace {
                    Trace::retrace(VALUES[s], q(s, a), p, self.mu[s][a])
                } else {
                    Trace::tree_backup(VALUES[s], q(s, a), p)
                }
            },
            |_, s| VALUES[*s],
        )
        .unwrap()[0]
    }
    fn average(
        &self,
        s: usize,
        depth: usize,
        first: Option<usize>,
        rows: &mut Vec<Row>,
        score: &impl Fn(&[Row]) -> f64,
    ) -> f64 {
        let legal = self.task.legal(s).unwrap();
        if depth == 0 || legal.is_empty() {
            return score(rows);
        }
        let mut mean = 0.;
        for &a in legal {
            let p = first.map_or(self.mu[s][a], |choice| f64::from(a == choice));
            if p == 0. {
                continue;
            }
            for b in self.task.outcomes(s, a).unwrap() {
                let next = if self.task.legal(b.next).unwrap().is_empty() {
                    Step::terminal(b.next, b.reward)
                } else {
                    Step {
                        discount: b.discount,
                        ..Step::new(b.next, b.reward)
                    }
                };
                rows.push(Transition {
                    observation: s,
                    action: a,
                    info: (),
                    next,
                });
                mean += p * b.probability * self.average(b.next, depth - 1, None, rows, score);
                rows.pop();
            }
        }
        mean
    }
}

#[test]
fn sampled_vtrace_matches_the_exact_chance_tree_at_each_boundary() {
    let task = cyclic();
    for (pi, mu) in [(PI, MU), (MU, MU), (PI, LEFT), (LEFT, RIGHT), (LEFT, PI)] {
        for gamma in [0., 0.85, 1.] {
            let model = task.vtrace_model(&pi, &mu, &VALUES, gamma).unwrap();
            for lambda in [0., 0.75, 1.] {
                let paths = Paths {
                    task: &task,
                    pi,
                    mu,
                    gamma,
                    lambda,
                };
                for depth in 0..=5 {
                    let expected = model.evaluate_policy(&FOLLOW, lambda, depth).unwrap();
                    for (s, &advantage) in expected.iter().enumerate() {
                        close(
                            advantage,
                            paths.average(s, depth, None, &mut vec![], &|rows| paths.vtrace(rows)),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn overlap_is_a_fixed_point_for_all_trace_lengths_on_cycles() {
    let task = cyclic();
    let mut overlap = [[0.; 2]; 3];
    for s in 0..2 {
        let target = TrainingTargets::<usize> {
            policy: PI[s].into_iter().enumerate().collect(),
            value: None,
        };
        let (_, shared) = target.normalized_overlap(&MU[s]).unwrap();
        for (a, p) in shared.policy {
            overlap[s][a] = p;
        }
    }
    let gamma = 0.9;
    let values = task.evaluate_mixture(&overlap, gamma, 300).unwrap();
    let goal = task.evaluate_mixture(&PI, gamma, 300).unwrap();
    assert!((values[0] - goal[0]).abs() > 0.01);
    let correction = task.vtrace_model(&PI, &MU, &values, gamma).unwrap();
    for lambda in [0., 0.75, 1.] {
        for steps in [1, 2, 100] {
            for x in correction.evaluate_policy(&FOLLOW, lambda, steps).unwrap() {
                close(x, 0.);
            }
        }
    }
}

#[test]
fn malformed_or_nonfinite_inputs_fail_even_at_unreachable_decisions() {
    let task = cyclic();
    assert_eq!(task.policy_model(&PI[..2]).unwrap_err(), Error::Shape);
    assert_eq!(
        task.vtrace_model(&PI, &MU[..2], &VALUES, 1.).unwrap_err(),
        Error::Shape
    );
    assert_eq!(
        task.vtrace_model(&PI, &MU, &VALUES[..2], 1.).unwrap_err(),
        Error::Shape
    );
    for gamma in [-0.1, 1.1, f64::NAN] {
        assert_eq!(
            task.vtrace_model(&PI, &MU, &VALUES, gamma).unwrap_err(),
            Error::Iteration
        );
    }
    let mut bad = PI;
    bad[2][1] = 1.;
    assert_eq!(
        task.policy_model(&bad).unwrap_err(),
        Error::Policy { state: 2 }
    );
    assert_eq!(
        task.vtrace_model(&bad, &MU, &VALUES, 0.).unwrap_err(),
        Error::Policy { state: 2 }
    );
    assert_eq!(
        task.vtrace_model(&PI, &bad, &VALUES, 1.).unwrap_err(),
        Error::Policy { state: 2 }
    );
    let mut invalid = VALUES;
    invalid[0] = f64::NAN;
    assert_eq!(
        task.vtrace_model(&PI, &RIGHT, &invalid, 1.).unwrap_err(),
        Error::NonFinite
    );
    assert_eq!(
        task.vtrace_model(&LEFT, &LEFT, &[f64::MAX, -f64::MAX, 0.], 1.)
            .unwrap_err(),
        Error::NonFinite
    );
}

// Deliberately biased and inconsistent with both the real rewards and the state baselines.
fn q(s: usize, a: usize) -> f64 {
    [[0.5, 3.5], [-6., 1.5]][s][a]
}

#[test]
fn action_corrections_start_after_the_forced_root_even_if_behavior_never_chooses_it() {
    let task = cyclic();
    for (pi, mu) in [(PI, MU), (MU, MU), (PI, LEFT), (LEFT, RIGHT), (LEFT, PI)] {
        for gamma in [0., 0.85, 1.] {
            let tree = task.tree_backup_model(&pi, &mu, &VALUES, gamma, q).unwrap();
            let retraced = task.retrace_model(&pi, &mu, &VALUES, gamma, q).unwrap();
            for (retrace, model) in [(false, &tree), (true, &retraced)] {
                for lambda in [0., 0.75, 1.] {
                    let paths = Paths {
                        task: &task,
                        pi,
                        mu,
                        gamma,
                        lambda,
                    };
                    for depth in 1..=5 {
                        let c = model.evaluate_policy(&FOLLOW, lambda, depth - 1).unwrap();
                        let continuation = VALUES
                            .iter()
                            .zip(c)
                            .map(|(v, delta)| v + lambda * delta)
                            .collect::<Vec<_>>();
                        for s in 0..task.states() {
                            for &a in task.legal(s).unwrap() {
                                let actual = task.action_value(s, a, gamma, &continuation).unwrap();
                                let expected =
                                    paths.average(s, depth, Some(a), &mut vec![], &|rows| {
                                        paths.action_return(rows, retrace)
                                    });
                                close(expected, actual);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn q_reads_only_the_overlap_once_per_action_regardless_of_outcome_count() {
    let task = cyclic();
    for (pi, mu) in [(PI, LEFT), (LEFT, PI)] {
        let mut queried = vec![];
        let mut lookup = |s, a| {
            queried.push((s, a));
            q(s, a)
        };
        task.tree_backup_model(&pi, &mu, &VALUES, 0.5, &mut lookup)
            .unwrap();
        task.retrace_model(&pi, &mu, &VALUES, 0.5, lookup).unwrap();
        assert_eq!(queried, [(0, 0), (1, 0), (0, 0), (1, 0)]);
    }
    let none = task
        .tree_backup_model(&RIGHT, &LEFT, &VALUES, 0.5, |_, _| panic!())
        .unwrap();
    assert_eq!(none.evaluate_policy(&FOLLOW, 1., 10).unwrap(), [0.; 3]);
    assert_eq!(
        task.retrace_model(&PI, &MU, &VALUES, 1., |_, _| f64::NAN)
            .unwrap_err(),
        Error::NonFinite
    );
}

#[test]
fn retrace_with_a_state_critic_yields_the_same_edges_as_vtrace() {
    let task = cyclic();
    for (pi, mu) in [(PI, MU), (RIGHT, LEFT)] {
        let state = task.vtrace_model(&pi, &mu, &VALUES, 0.7).unwrap();
        let action = task
            .retrace_model(&pi, &mu, &VALUES, 0.7, |s, _| VALUES[s])
            .unwrap();
        for s in 0..task.states() {
            assert_eq!(state.outcomes(s, 0), action.outcomes(s, 0));
        }
    }
}

#[test]
fn regularized_chance_tree_matches_the_soft_bellman_fixed_point() {
    use crate::rl::Discrete;
    use crate::root::{PriorUpdate, PriorValue};
    let task = cyclic();
    for bound in [None, Some(0.04)] {
        let gamma = 0.75;
        let mut rule = PriorUpdate::new(1.3).with_value(PriorValue::Soft);
        rule.max_kl = bound;
        let mut plan = task.iterate(gamma, 1e-14, 500, rule).unwrap();
        let states = [0, 1].map(|i| Discrete::new(i, [0, 1]));
        let pair = plan.policy.targets_with_costs(&states.each_ref()).unwrap();
        let (targets, mut costs): (Vec<_>, Vec<_>) = pair.into_rows().unzip();
        let pi = task
            .mixture_from_targets(targets.iter().enumerate())
            .unwrap();
        costs.push(PolicyCost::default());
        assert!(costs.iter().any(|c| !c.is_zero()));
        let values = plan.policy.source.continuation();
        let charged = task.policy_model_with_costs(&pi, &costs).unwrap();
        let exact = charged.evaluate_policy(&FOLLOW, gamma, 200).unwrap();
        for (&v, w) in values.iter().zip(exact) {
            close(v, w);
        }
        let centered = task
            .vtrace_model_with_costs(&pi, &pi, values, gamma, &costs)
            .unwrap();
        for lambda in [0., 0.4, 1.] {
            for c in centered.evaluate_policy(&FOLLOW, lambda, 50).unwrap() {
                close(c, 0.);
            }
        }
        let off = task
            .vtrace_model_with_costs(&pi, &MU, values, gamma, &costs)
            .unwrap();
        let partial = off.evaluate_policy(&FOLLOW, 0.5, 1).unwrap();
        for s in 0..2 {
            let expected = (0..2)
                .map(|a| {
                    let q = task.action_value(s, a, gamma, values).unwrap();
                    pi[s][a].min(MU[s][a]) * (costs[s].apply(q).unwrap() - values[s])
                })
                .sum();
            close(partial[s], expected);
        }
        assert_eq!(
            task.policy_model_with_costs(&pi, &[]).unwrap_err(),
            Error::Shape
        );
        costs[2] = PolicyCost::from_units(0, PriorValue::Soft, 0.5, false).unwrap();
        assert_eq!(
            task.vtrace_model_with_costs(&pi, &MU, values, gamma, &costs)
                .unwrap_err(),
            Error::Policy { state: 2 }
        );
    }
}
