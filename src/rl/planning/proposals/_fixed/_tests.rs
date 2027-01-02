use super::*;
use crate::rl::planning::{Generator, Play, SampledPlanner, proposals::Proposal};
use crate::rl::{ActionEstimate, ActionEvaluator, ActionQuery, End, reanalyze};
use crate::root::{Branch, Rule};
use crate::sampled::Widening;
use crate::search::{Interior, Noise, RootPolicy};

mod horizon;
mod plan;

fn slots(n: u16) -> NonZeroU16 {
    NonZeroU16::new(n).unwrap()
}

#[test]
fn fixed_sampled_and_one_visit_per_action_have_identical_targets() {
    let propose = Generator::new(|_: &f64, rng| rng.open01(), |s| *s + 2.);
    let step = |s: &f64, a: &f64| Ok::<_, ()>(Step::new(*s + a, s - a));
    let mut model = Candidates::new(slots(4), step, propose);
    model.gamma = 0.5;
    let mut planner = Planner::new(model, 4);
    planner.spec.noise = Noise::Zero;
    planner.play = Play::Improved;
    let mut uct = SampledPlanner::new(|s, a, _: &mut Rng| step(s, a), propose, 4);
    uct.config.actions = Widening::Fixed(NonZeroU32::new(4).unwrap());
    uct.config.outcomes = Widening::ONE;
    uct.config.max_depth = 1;
    uct.gamma = 0.5;
    for seed in 0_u32..12 {
        let state = f64::from(seed) * 0.25;
        for rule in [
            Rule::GREEDY,
            Rule::Boltzmann(0.3),
            Rule::Elite(2),
            Rule::Visits,
        ] {
            let mut fixed = planner
                .proposed()
                .with_horizon(NonZeroU32::MIN)
                .with_rule(rule);
            let mut rng = Rng::new(u64::from(seed));
            let mut sampled = rng.clone();
            let result = fixed.act(&state, &mut rng).unwrap();
            uct.target = rule.into();
            let other = uct.act(&state, &mut sampled).unwrap();
            assert_eq!(result.info, other.info);
            let direct = rule
                .targets(
                    0,
                    result.info.policy.iter().map(|&(a, _)| {
                        let predicted = step(&state, &a).unwrap();
                        Branch::new(a, predicted.backup(0.5).apply(predicted.observation + 2.))
                    }),
                )
                .unwrap();
            assert_eq!(result.info, direct);
            let query = ActionQuery {
                observation: &state,
                action: Some(&result.action),
                seed: u64::from(seed),
            };
            let [value] = fixed.evaluate_actions(&[query]).unwrap()[..] else {
                panic!()
            };
            assert_eq!(uct.evaluate_actions(&[query]).unwrap(), [value]);
            assert_eq!(value.value, direct.value.unwrap());
            let p = direct
                .probability_of(crate::root::Selection::Sample, |&a| a == result.action)
                .unwrap();
            assert_eq!(value.probability, p);
            let one = crate::rl::returns::Lambda::new(1.).unwrap();
            assert_eq!(value.retrace(p).coefficient(one), Ok(1.));
            let transition = step(&state, &result.action).unwrap();
            assert_eq!(
                value.q,
                transition.backup(0.5).apply(transition.observation + 2.)
            );
            assert!(
                result
                    .info
                    .policy
                    .iter()
                    .any(|&(a, p)| a == result.action && p > 0.)
            );
        }
    }
}

#[derive(Default)]
struct Weighted {
    weights: Vec<f64>,
    batches: Vec<Vec<i32>>,
}
impl Proposal<i32> for Weighted {
    type Action = u8;
    type Candidate = (usize, u8);
    type Parameters = i32;
    type Error = &'static str;
    fn predict(
        &mut self,
        states: &[&i32],
        out: &mut Vec<Prediction<i32>>,
    ) -> Result<(), Self::Error> {
        let xs = states.iter().map(|&&x| x).collect::<Vec<_>>();
        self.batches.push(xs.clone());
        for s in xs {
            if s == -3 {
                return Err("failed predictor");
            }
            out.push(Prediction {
                policy: s,
                value: f64::from(s),
            });
        }
        Ok(())
    }
    fn draw(
        &self,
        s: &i32,
        policy: &i32,
        slot: usize,
        _: &mut Rng,
    ) -> Result<Self::Candidate, Self::Error> {
        assert_eq!(s, policy);
        Ok((slot, (slot / 2) as u8))
    }
    fn action(&self, candidate: Self::Candidate) -> u8 {
        candidate.1
    }
    fn log_weight(&self, _: &i32, _: &i32, c: Self::Candidate) -> f64 {
        self.weights[c.0]
    }
}

fn move_one(&s: &i32, &a: &u8) -> Result<Step<i32>, &'static str> {
    let x = f64::from(a);
    match s {
        0 => Ok(Step::terminal(-99, x)),
        1 => Ok(Step {
            end: End::Truncated,
            ..Step::new(7, x)
        }),
        2..=5 => Ok(Step::new(s - 1, x)),
        -1 => Ok(Step::new(-3, x)),
        -4 => Ok(Step::new(1, f64::NAN)),
        -5 => Ok(Step {
            discount: 2.,
            ..Step::terminal(1, x)
        }),
        _ => Err("invalid action"),
    }
}

#[test]
fn fixed_menu_rejects_oversized_elites_before_acting_or_querying() {
    let proposal = Weighted {
        weights: vec![0.; 2],
        ..Default::default()
    };
    let mut planner = Planner::new(Candidates::new(slots(2), move_one, proposal), 16);
    let mut actor = planner.proposed().with_rule(Rule::Elite(3));
    let query = ActionQuery {
        seed: 7,
        observation: &0,
        action: None,
    };
    assert_eq!(
        actor.act(&0, &mut Rng::new(7)),
        Err(PlanError::InvalidPolicy)
    );
    assert_eq!(
        actor.evaluate_actions(&[query]),
        Err(PlanError::InvalidPolicy)
    );
    assert!(planner.evaluator.model.batches.is_empty());
}

#[test]
fn sampled_prior_is_the_ratio_on_slots_and_contains_the_empirical_multiplicity() {
    let mut model = Candidates::new(
        slots(4),
        move_one,
        Weighted {
            weights: vec![1000., 1000., 1000. + 2_f64.ln(), f64::NEG_INFINITY],
            ..Default::default()
        },
    );
    let menu = |model: &Candidates<_, _, _, _>| {
        model.menu(
            State::Root(&1),
            10,
            None,
            Prediction {
                value: 2.,
                policy: 1,
            },
        )
    };
    let Node::Decision {
        actions,
        priors,
        handle: Some(handle),
        ..
    } = menu(&model).unwrap()
    else {
        panic!("no decision")
    };
    assert_eq!(actions, [0, 1, 2, 3]);
    assert_eq!(priors, [0.5, 0.5, 1., 0.]);
    assert_eq!(handle.draws[0].0.1, handle.draws[1].0.1);
    assert_ne!(handle.draws[0].1, handle.draws[1].1);
    for weight in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
        model.model.weights.fill(weight);
        assert!(matches!(menu(&model), Err(Error::InvalidWeight)));
    }
}

#[test]
fn all_allocators_use_the_same_candidates_across_batches_and_masks() {
    let mut model = Candidates::new(
        slots(4),
        move_one,
        Weighted {
            weights: vec![0.; 4],
            ..Default::default()
        },
    );
    model.gamma = 0.25;
    let mut planner = Planner::new(model, 64);
    planner.spec.noise = Noise::Zero;
    planner.spec.exclude = vec![1];
    planner.packet = 4;
    let inputs = [(12, &0), (7, &1), (3, &4)];
    for interior in [
        Interior::default(),
        Interior::Uct { c: 2. },
        Interior::Puct {
            c: 1.,
            fpu: 0.,
            loss: None,
        },
    ] {
        planner.config.interior = interior;
        for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 4 }] {
            planner.spec.root = root;
            let selected = reanalyze(&mut planner.proposed(), inputs).unwrap();
            assert!(
                planner
                    .evaluator
                    .model
                    .batches
                    .iter()
                    .all(|s| !s.contains(&-99))
            );
            for (choice, (seed, s)) in selected.into_iter().zip(inputs) {
                let scalar = planner.proposed().act(s, &mut Rng::new(seed)).unwrap();
                assert_eq!(choice, scalar);
                assert!(
                    choice
                        .info
                        .policy
                        .iter()
                        .all(|&((slot, _), p)| slot != 1 || p == 0.)
                );
                assert!((choice.info.policy.iter().map(|r| r.1).sum::<f64>() - 1.).abs() < 1e-6);
                if *s < 2 {
                    let value = choice
                        .info
                        .policy
                        .iter()
                        .map(|&((_, a), p)| p * (f64::from(a) + if *s == 1 { 1.75 } else { 0. }))
                        .sum::<f64>();
                    assert!((choice.info.value.unwrap() - value).abs() < 1e-10);
                }
            }
        }
    }
    planner.spec.root = RootPolicy::Interior;
    planner.config.interior = Interior::Uct { c: 1. };
    let restricted = planner
        .proposed()
        .with_rule(Rule::Visits)
        .act(&1, &mut Rng::new(7))
        .unwrap();
    assert_eq!(restricted.info.policy.len(), 3);
    assert!(
        restricted
            .info
            .policy
            .iter()
            .all(|&((slot, _), _)| slot != 1)
    );
}

#[test]
fn cuts_and_failed_batches_preserve_the_callers_error() {
    let model = Candidates::new(
        slots(2),
        move_one,
        Weighted {
            weights: vec![0.; 2],
            ..Default::default()
        },
    );
    let mut planner = Planner::new(model, 8);
    for (s, cause) in [
        (-1, Error::Proposal("failed predictor")),
        (-2, Error::Dynamics("invalid action")),
        (-3, Error::Proposal("failed predictor")),
        (-4, Error::Search(sampled::Error::InvalidUtility)),
        (-5, Error::Search(sampled::Error::InvalidDiscount)),
    ] {
        assert_eq!(
            planner.proposed().act(&s, &mut Rng::new(7)),
            Err(PlanError::Model)
        );
        assert_eq!(planner.evaluator.last_error(), Some(&cause));
    }
    planner.evaluator.lambda = 0.;
    planner.evaluator.gamma = 0.5;
    let choice = planner.proposed().act(&3, &mut Rng::new(7)).unwrap();
    assert_eq!(choice.info.value, Some(1.));
    assert_eq!(planner.evaluator.last_error(), None);
    planner.evaluator.lambda = -1.;
    assert_eq!(
        planner.proposed().act(&3, &mut Rng::new(7)),
        Err(PlanError::Model)
    );
    assert_eq!(planner.evaluator.last_error(), Some(&Error::InvalidLambda));
    planner.evaluator.gamma = f64::INFINITY;
    assert_eq!(
        planner.proposed().act(&3, &mut Rng::new(7)),
        Err(PlanError::Model)
    );
    assert_eq!(
        planner.evaluator.last_error(),
        Some(&Error::Search(sampled::Error::InvalidDiscount))
    );
}

#[test]
fn fixed_menu_counts_all_slots_of_a_physical_action_in_replay() {
    use crate::rl::{
        Transition,
        returns::{TraceConfig, reanalyze_vtrace},
    };
    let model = Candidates::new(
        slots(4),
        move_one,
        Weighted {
            weights: vec![0.; 4],
            ..Default::default()
        },
    );
    let mut planner = Planner::new(model, 4);
    planner.spec.noise = Noise::Zero;
    let query = |action| ActionQuery {
        observation: &0,
        action,
        seed: 13,
    };
    let batch = [query(Some(&0)), query(Some(&1)), query(None)];
    for target in [
        Target::Improved,
        Target::Recommended,
        Rule::Visits.into(),
        Rule::GREEDY.into(),
        Rule::Boltzmann(0.25).into(),
        crate::root::PriorUpdate::reverse_kl(3.)
            .with_max_kl(0.1)
            .with_value(crate::root::PriorValue::Soft)
            .into(),
    ] {
        let mut teacher = planner.proposed().with_target(target);
        let (decision, actor_cost) = teacher.act_with_cost(&0, &mut Rng::new(13)).unwrap();
        let labels = decision.info;
        let estimates = teacher.evaluate_actions(&batch).unwrap();
        let value = labels.value.unwrap();
        for a in 0_u8..=1 {
            let p = labels
                .probability_of(crate::root::Selection::Sample, |&(_, b)| b == a)
                .unwrap();
            assert_eq!(
                estimates[usize::from(a)],
                ActionEstimate {
                    value,
                    probability: p,
                    q: f64::from(a)
                }
            );
        }
        assert_eq!(estimates[2], ActionEstimate::bootstrap(value));
        if matches!(target, Target::Prior(_)) {
            let priced = teacher.evaluate_action_costs(&batch).unwrap();
            for (row, cost) in priced.into_rows() {
                assert_eq!(cost, actor_cost);
                assert!(!cost.is_zero());
                assert!((cost.apply(estimates[1].probability).unwrap() - row.value).abs() < 1e-12);
            }
        }
        assert_eq!(
            teacher.evaluate_actions(&[query(Some(&9))]),
            Err(PlanError::NoAction)
        );
    }
    let mut teacher = planner.proposed().with_rule(Rule::Visits);
    let rows = [Transition {
        observation: 0,
        action: 1,
        next: Step::terminal(9, 2.),
        info: 1.,
    }];
    let answer = reanalyze_vtrace(&rows, &mut teacher, TraceConfig::default(), |&p| p).unwrap();
    assert_eq!(answer[0].target, 1.25);
    assert_eq!(answer[0].advantage, 0.75);
}

#[test]
fn fresh_menu_reuses_completion_and_explicit_targets_skip_missing_edges() {
    let model = Candidates::new(
        slots(4),
        move_one,
        Weighted {
            weights: vec![0.; 4],
            ..Default::default()
        },
    );
    let mut planner = Planner::new(model, 0);
    planner.spec.noise = Noise::Zero;
    let query = |action| ActionQuery {
        observation: &3,
        action: Some(action),
        seed: 32,
    };
    let batch = [query(&0), query(&1)];
    for mode in [Target::Improved, Target::Recommended] {
        let mut teacher = planner.proposed().with_target(mode);
        let got = teacher.evaluate_actions(&batch).unwrap();
        assert_eq!(got[0].q, 3.);
        assert_eq!(got[1].q, 3.);
        assert_eq!(got[0].value, 3.);
        assert_eq!(got[1].value, 3.);
        assert_eq!(got[0].probability + got[1].probability, 1.);
    }
    let mut planner = Planner::new(planner.evaluator, 8);
    planner.spec.exclude = vec![2, 3];
    let mut weighted = planner.proposed().with_rule(Rule::GREEDY);
    assert_eq!(
        weighted.evaluate_actions(&[query(&1)]),
        Err(PlanError::NoAction)
    );
    assert_eq!(
        weighted.evaluate_actions(&[query(&0)]).unwrap()[0].probability,
        1.
    );
    assert!(weighted.evaluate_actions(&[]).unwrap().is_empty());
}
