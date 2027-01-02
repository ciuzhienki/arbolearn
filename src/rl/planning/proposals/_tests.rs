use super::*;
use crate::rl::{
    ActionEvaluator, ActionQuery, BatchInput, BatchPolicy, Policy, Runner, Simulator, Transition,
    reanalyze, returns::lambda_returns,
};
use crate::sampled::{Pooling, Scenarios, Widening};

#[derive(Default)]
pub(super) struct Guided {
    pub(super) batches: Vec<Vec<i32>>,
    fail: Option<&'static str>,
}

impl Proposal<i32> for Guided {
    type Parameters = i32;
    type Action = f64;
    type Candidate = (i32, f64);
    type Error = &'static str;

    fn predict(
        &mut self,
        states: &[&i32],
        out: &mut Vec<Prediction<i32>>,
    ) -> Result<(), Self::Error> {
        self.batches.push(states.iter().map(|&&s| s).collect());
        for &&s in states {
            match self.fail {
                Some("short") => return Ok(()),
                Some("predict") => return Err("predict"),
                _ => {}
            }
            out.push(Prediction {
                policy: s,
                value: if self.fail == Some("nan") {
                    f64::NAN
                } else {
                    f64::from(s)
                },
            });
        }
        Ok(())
    }

    fn draw(
        &self,
        state: &i32,
        policy: &i32,
        _: usize,
        rng: &mut Rng,
    ) -> Result<(i32, f64), Self::Error> {
        assert_eq!(state, policy);
        if self.fail == Some("draw") {
            return Err("draw");
        }
        Ok((*policy, rng.open01()))
    }

    fn action(&self, (state, sample): Self::Candidate) -> f64 {
        f64::from(state) + sample
    }
}

pub(super) fn dynamics(&s: &i32, &a: &f64, rng: &mut Rng) -> Result<Step<i32>, &'static str> {
    assert!((f64::from(s)..f64::from(s) + 1.).contains(&a));
    let noise = rng.open01();
    Ok(match s {
        0 => Step::terminal(-99, a),
        1 => Step {
            end: End::Truncated,
            discount: 0.5,
            ..Step::new(-13, a)
        },
        2 => Step {
            discount: 0.,
            ..Step::new(-99, a)
        },
        3..=5 => Step::new(s - 1, a + noise),
        6 => Step::terminal(0, f64::NAN),
        7 => Step {
            discount: -1.,
            ..Step::terminal(0, 0.)
        },
        _ => return Err("simulation"),
    })
}

#[test]
fn mixed_batches_match_scalar_sampling_and_keep_the_original_candidate() {
    let mut planner = SampledPlanner::new(dynamics, Guided::default(), 32);
    planner.gamma = 0.25;
    let roots = [(7, &4), (4, &0), (17, &1), (3, &2), (9, &5)];
    for play in [Play::Recommended, Play::Improved] {
        for rule in [
            Rule::Visits,
            Rule::GREEDY,
            Rule::Boltzmann(0.05),
            Rule::Elite(3),
        ] {
            planner.play = play;
            planner.target = rule.into();
            planner.model.batches.clear();
            let choices = reanalyze(&mut planner, roots).unwrap();
            let batches = &planner.model.batches;
            assert_eq!(batches[0], [4, 0, 1, 2, 5]);
            assert_eq!(batches[1], [3, -13, 4]);
            assert!(batches.iter().flatten().all(|s| *s != -99));
            for ((seed, state), choice) in roots.iter().zip(choices) {
                let other = planner.act(state, &mut Rng::new(*seed)).unwrap();
                assert_eq!(choice, other);
                assert!(
                    choice
                        .info
                        .policy
                        .iter()
                        .any(|&(x, _)| planner.model.action(x) == choice.action)
                );
                if **state < 3 {
                    let extra = if **state == 1 {
                        -13. * 0.5 * planner.gamma
                    } else {
                        0.
                    };
                    let expected = choice
                        .info
                        .policy
                        .iter()
                        .map(|&(x, p)| p * (planner.model.action(x) + extra))
                        .sum::<f64>();
                    assert!((expected - choice.info.value.unwrap()).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn a_deterministic_chain_backs_up_each_new_prefix_with_the_same_lambda_as_replay() {
    let generator = Generator::new(|_: &u32, _| 0.25, |&s| f64::from(s) * 2.);
    let step = |&s: &u32, &a: &f64, _: &mut Rng| {
        Ok::<_, ()>(Step {
            discount: 0.75,
            ..Step::new(s + 1, a + f64::from(s))
        })
    };
    let mut actor = SampledPlanner::new(step, generator, 1);
    actor.config.actions = Widening::ONE;
    actor.config.outcomes = Widening::ONE;
    actor.config.max_depth = 7;
    actor.gamma = 0.8;
    for lambda in [0., 0.25, 0.8, 1.] {
        actor.lambda = lambda;
        let mut sum = 0.;
        for simulations in 1..=12 {
            let rows: Vec<_> = (0..simulations.min(7))
                .map(|s| Transition {
                    observation: s,
                    action: 0.25,
                    info: (),
                    next: step(&s, &0.25, &mut Rng::new(0)).unwrap(),
                })
                .collect();
            sum += lambda_returns(&rows, actor.gamma, lambda, |&s| 2. * f64::from(s)).unwrap()[0];
            actor.config.simulations = simulations;
            let targets = actor.search(&[(21, &0)]).unwrap()[0].training_targets();
            assert!((targets.value.unwrap() - sum / f64::from(simulations)).abs() < 1e-12);
        }
    }
}

#[test]
fn rejected_predictions_preserve_typed_causes_and_allow_real_decisions_to_retry() {
    let mut planner = SampledPlanner::new(dynamics, Guided::default(), 4);
    assert!(planner.search(&[]).unwrap().is_empty());
    assert!(planner.model.batches.is_empty());
    let bad = |e| Error::Search(e);
    let mut env = Runner::new(Simulator::new(|_| Ok(0), dynamics), 66);
    for (fail, error) in [
        (
            "short",
            Error::Count {
                expected: 1,
                received: 0,
            },
        ),
        ("predict", Error::Proposal("predict")),
        ("draw", Error::Proposal("draw")),
        ("nan", bad(sampled::Error::InvalidUtility)),
    ] {
        planner.model.fail = Some(fail);
        assert_eq!(
            env.step(&mut planner),
            Err(crate::rl::RunError::Policy(error))
        );
        assert_eq!(env.current(), Some(&0));
    }
    planner.model.fail = None;
    assert_eq!(
        env.step(&mut planner).unwrap(),
        Runner::new(Simulator::new(|_| Ok(0), dynamics), 66)
            .step(&mut planner)
            .unwrap()
    );
    for (s, e) in [
        (6, bad(sampled::Error::InvalidUtility)),
        (7, bad(sampled::Error::InvalidDiscount)),
        (8, Error::Dynamics("simulation")),
    ] {
        assert_eq!(planner.search(&[(1, &0), (8, &s)]), Err(e));
    }
    planner.gamma = -1.;
    assert_eq!(
        planner.search(&[(1, &0)]),
        Err(bad(sampled::Error::InvalidDiscount))
    );
    planner.gamma = 0.;
    planner.lambda = f64::NAN;
    assert_eq!(planner.search(&[(1, &0)]), Err(Error::InvalidLambda));
    planner.lambda = 0.5;
    planner.model.batches.clear();
    planner.search(&[(1, &1)]).unwrap();
    assert_eq!(planner.model.batches, [vec![1]]);
    planner.target = Rule::Elite(3).into();
    assert_eq!(
        planner.act(&1, &mut Rng::new(1)),
        Err(Error::Target(root::Error::InvalidRule))
    );
    assert_eq!(planner.model.batches, [vec![1]]);
}

#[test]
fn impossible_elites_fail_before_prediction_but_raw_search_stays_available() {
    let mut planner = SampledPlanner::new(dynamics, Guided::default(), 16)
        .with_rule(Rule::Elite(3))
        .with_batch_limit(1);
    planner.config.outcomes = Widening::Always;
    planner.config.schedule.scenarios = Scenarios::Shared;
    let roots = [(7, &0), (9, &1)];
    let mut inputs = BatchInput::for_reanalysis(roots);
    let queries = roots.map(|(seed, observation)| ActionQuery {
        seed,
        observation,
        action: None,
    });
    let error = Error::Target(root::Error::InvalidRule);
    let mut actor = planner.paired_halving(2).unwrap();
    assert!(actor.act_batch(&mut []).unwrap().is_empty());
    assert!(actor.evaluate_actions(&[]).unwrap().is_empty());
    assert_eq!(actor.act_batch(&mut inputs), Err(error));
    assert_eq!(actor.evaluate_actions(&queries), Err(error));
    for (input, (seed, _)) in inputs.iter_mut().zip(roots) {
        assert_eq!(*input.parts().1, Rng::new(seed));
    }
    assert!(planner.model.batches.is_empty());
    let raw = planner.search_halving(&roots, 2).unwrap();
    assert!(raw.iter().all(|result| result.slots().len() == 2));

    // Four complete passes leave no visits for elimination. The floor
    // remains two, but all four slots can participate in the elite label.
    planner.config.schedule.initial_rounds = 4;
    let mut actor = planner.paired_halving(2).unwrap();
    let rows = actor.act_batch(&mut inputs).unwrap();
    assert!(rows.iter().all(|row| row.info.policy.len() == 4));
    assert_eq!(actor.evaluate_actions(&queries).unwrap().len(), 2);
}

#[test]
fn partial_round_counts_survivors_and_merging_rechecks_the_actual_support() {
    let generator = Generator::new(|_: &(), _| 0_u8, |_| 0.);
    let step = |_: &(), _: &u8, _: &mut Rng| Ok::<_, ()>(Step::terminal((), 1.));
    let mut planner = SampledPlanner::new(step, generator, 9).with_rule(Rule::Elite(2));
    planner.config.actions = Widening::Fixed(std::num::NonZeroU32::new(4).unwrap());
    planner.config.outcomes = Widening::Always;
    planner.config.schedule.initial_rounds = 2;
    // Only one survivor gets the ninth visit. Both remain eligible.
    let mut rng = Rng::new(23);
    let mut actor = planner.halving(2).unwrap();
    assert_eq!(actor.act(&(), &mut rng).unwrap().info.policy.len(), 2);
    let mut merged = actor.pooled_by(Pooling::Merge, |a| a);
    assert_eq!(
        merged.act(&(), &mut rng),
        Err(Error::Target(root::Error::InvalidRule))
    );
}

#[test]
fn a_recommendation_keeps_one_sample_even_with_duplicate_physical_actions() {
    let proposal = Generator::new(|_: &(), _| 0, |_| 0.);
    let step = |_: &(), _: &usize, _: &mut Rng| Ok::<_, ()>(Step::terminal((), 2.));
    let mut planner = SampledPlanner::sweep(step, proposal, 4).with_target(Target::Recommended);
    let result = planner.act(&(), &mut Rng::new(1)).unwrap();
    assert_eq!(result.info.value, Some(2.));
    assert_eq!(result.info.policy, [(0, 1.), (0, 0.), (0, 0.), (0, 0.)]);
    let mut uniform = planner.with_rule(Rule::Visits);
    let labels = uniform.act(&(), &mut Rng::new(1)).unwrap().info;
    assert_eq!(labels.policy, [(0, 0.25); 4]);
}
