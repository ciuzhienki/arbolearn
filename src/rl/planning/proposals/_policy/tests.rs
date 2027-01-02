use super::*;
use crate::rl::{
    Step, Transition,
    planning::Generator,
    reanalyze,
    returns::{TraceConfig, reanalyze_vtrace},
};
use crate::root::{Rule, Target};

fn labels<C: Copy>(out: &Outcome<C>, mode: Target) -> Result<TrainingTargets<C>, root::Error> {
    match mode {
        Target::Improved | Target::Weighted(Rule::Visits) => Ok(out.training_targets()),
        Target::Recommended => out.recommended_targets().ok_or(root::Error::NoDecision),
        Target::Weighted(rule) => out.targets_with(rule),
        Target::Prior(update) => out.targets_with(update),
    }
}

fn step(_: &(), &a: &u8, rng: &mut Rng) -> Result<Step<()>, ()> {
    Ok(Step::terminal(
        (),
        if a == 0 {
            10. * f64::from(rng.open01() < 0.5)
        } else {
            6.
        },
    ))
}

#[test]
fn teaching_labels_match_owned_reads_when_reusing_wide_scratch() {
    let propose = Generator::new(|_: &(), rng| u8::from(rng.open01() < 0.5), |_| 0.);
    let mut scratch = Vec::new();
    for width in [130, 65, 2, 64, 95] {
        let mut planner = SampledPlanner::sweep(step, propose, width);
        let out = planner.search(&[(9, &())]).unwrap().pop().unwrap();
        for target in [
            Target::Improved,
            Target::Recommended,
            Rule::Boltzmann(2.).into(),
            Rule::Elite(2).into(),
            root::PriorUpdate::new(1.).with_max_kl(0.01).into(),
            root::PriorUpdate::reverse_kl(2.)
                .with_value(root::PriorValue::Soft)
                .into(),
        ] {
            scratch.fill(f64::NAN);
            let expected = labels(&out, target).unwrap();
            let row = out.evaluate_target(target).unwrap();
            assert_eq!(row.value(), expected.value.unwrap());
            assert_eq!(
                row.targets()
                    .policy
                    .into_iter()
                    .map(|(&a, p)| (a, p))
                    .collect::<Vec<_>>(),
                expected.policy
            );
            let mut slots = Vec::new();
            let (value, _) = out
                .visit_target(target, &mut scratch, |m, p| slots.push((m.action, p)))
                .unwrap();
            assert_eq!(Some(value), expected.value);
            assert_eq!(slots, expected.policy);
        }
    }
}

#[test]
fn queries_follow_the_distribution_over_physical_actions() {
    let generate = Generator::new(|_: &(), rng| u8::from(rng.open01() < 0.5), |_| 0.);
    let mut planner = SampledPlanner::sweep(step, generate, 64).with_batch_limit(1);
    let seed = 23;
    let q = |a| ActionQuery {
        observation: &(),
        action: a,
        seed,
    };
    let queries = [q(Some(&0)), q(Some(&1)), q(None)];
    for target in [
        Target::Improved,
        Target::Recommended,
        Rule::GREEDY.into(),
        Rule::Boltzmann(2.).into(),
        root::PriorUpdate::new(2.).with_max_kl(0.03).into(),
        root::PriorUpdate::reverse_kl(8.)
            .with_max_kl(0.05)
            .with_value(root::PriorValue::Soft)
            .into(),
    ] {
        planner.target = target;
        let raw = planner.evaluate_actions(&queries).unwrap();
        let (sample, actor_cost) = planner.act_with_cost(&(), &mut Rng::new(23)).unwrap();
        assert_eq!(raw[0].value, sample.info.value.unwrap());
        for (a, x) in raw.iter().take(2).enumerate() {
            assert_eq!(
                Some(x.probability),
                sample
                    .info
                    .probability_of(root::Selection::Sample, |&b| usize::from(b) == a)
            );
        }
        assert!((raw[0].probability + raw[1].probability - 1.).abs() < 1e-12);
        assert_eq!(raw[2], ActionEstimate::bootstrap(raw[0].value));
        check_charge(&mut planner, &queries, &raw, actor_cost);
        let orig = planner
            .search(&[(Rng::new(seed).next_u64(), &())])
            .unwrap()
            .pop()
            .unwrap();
        for mode in [Pooling::ShareMeans, Pooling::Merge] {
            let out = orig.clone().pooled_by(mode, |a| a).unwrap();
            let mut pool = planner.pooled_by(mode, |a| a);
            let predicted = pool.evaluate_actions(&queries).unwrap();
            let (draw, actor_cost) = pool.act_with_cost(&(), &mut Rng::new(23)).unwrap();
            check_charge(&mut pool, &queries, &predicted, actor_cost);
            assert_eq!(
                predicted[2],
                ActionEstimate::bootstrap(draw.info.value.unwrap())
            );
            assert_eq!(draw.info, labels(&out, target).unwrap());
            assert_eq!(
                reanalyze(&mut pool, [(23, &()), (23, &())]).unwrap(),
                [draw.clone(), draw]
            );
            for (a, x) in predicted.iter().take(2).enumerate() {
                let mean = out
                    .policy
                    .iter()
                    .find(|m| m.action as usize == a)
                    .unwrap()
                    .mean;
                assert!((x.q - mean).abs() < 1e-12);
                let prob = labels(&out, target)
                    .unwrap()
                    .probability_of(root::Selection::Sample, |&b| usize::from(b) == a);
                assert_eq!(Some(x.probability), prob);
            }
        }
    }
    assert_eq!(
        planner.evaluate_actions(&[q(Some(&2))]),
        Err(Error::Target(root::Error::NoDecision))
    );
    planner.target = Rule::Elite(3).into();
    assert_eq!(
        planner
            .pooled_by(Pooling::Merge, |a| a)
            .act(&(), &mut Rng::new(1)),
        Err(Error::Target(root::Error::InvalidRule))
    );
}

#[test]
fn a_sampled_policy_can_reanalyze_a_terminal_action() {
    let generate = Generator::new(|_: &(), rng| u8::from(rng.open01() < 0.5), |_| 0.);
    let mut planner = SampledPlanner::new(step, generate, 128).with_rule(Rule::Boltzmann(1.));
    let mut pool = planner.pooled_by(Pooling::Merge, |a| a);
    let row = Transition {
        observation: (),
        action: 0,
        info: 0.9,
        next: Step::terminal((), 10.),
    };
    let config = TraceConfig::default();
    let labels = reanalyze_vtrace(&[row], &mut pool, config, |&p| p).unwrap();
    let x = pool
        .evaluate_actions(&[ActionQuery {
            seed: config.seed,
            observation: &(),
            action: Some(&0),
        }])
        .unwrap()[0];
    assert!(
        (labels[0].target - (x.value + (x.probability / 0.9).min(1.) * (10. - x.value))).abs()
            < 1e-12
    );
}

fn check_charge(
    planner: &mut impl ActionEvaluator<(), u8, Error = Error<(), std::convert::Infallible>>,
    queries: &[ActionQuery<'_, (), u8>],
    estimates: &[ActionEstimate],
    actor_cost: root::PolicyCost,
) {
    let raw = estimates[0].q * estimates[0].probability + estimates[1].q * estimates[1].probability;
    let rows = planner.evaluate_action_costs(queries).unwrap().into_rows();
    for ((v, cost), expected) in rows.zip(estimates) {
        assert_eq!(v, *expected);
        assert_eq!(cost, actor_cost);
        assert!((cost.apply(raw).unwrap() - v.value).abs() < 1e-12);
    }
}

#[test]
fn halving_plays_and_prices_the_same_conditional_root_in_replay() {
    use crate::rl::control::ActionProbability;
    let model = Generator::new(|_: &(), rng| rng.open01(), |_| 0.);
    let dynamics =
        |_: &(), &a: &f64, rng: &mut Rng| Ok::<_, ()>(Step::terminal((), a + 0.5 * rng.open01()));
    let mut planner = SampledPlanner::repeated_sweep(
        dynamics,
        model,
        12,
        sampled::RootSchedule {
            initial_rounds: 1,
            scenarios: sampled::Scenarios::Shared,
        },
    )
    .unwrap()
    .with_batch_limit(1);
    planner.config.simulations = 53;
    planner.target = root::PriorUpdate::new(0.3)
        .with_value(root::PriorValue::Soft)
        .into();
    assert!(matches!(
        planner.halving(13),
        Err(sampled::Error::InvalidConfig)
    ));
    for seed in [11, 12, 13] {
        let candidates = planner
            .search_halving(&[(Rng::new(seed).next_u64(), &())], 3)
            .unwrap()
            .pop()
            .unwrap();
        let finalists = candidates.retained();
        let expected = labels(&finalists, planner.target).unwrap();
        let queries: Vec<_> = candidates
            .root()
            .policy
            .iter()
            .map(|m| ActionQuery {
                seed,
                observation: &(),
                action: Some(&m.action),
            })
            .collect();
        let mut actor = planner.halving(3).unwrap();
        let (choice, cost) = actor.act_with_cost(&(), &mut Rng::new(seed)).unwrap();
        assert_eq!(choice.info, expected);
        assert_eq!(choice.info.policy.len(), 3);
        let mut lanes = BatchInput::for_reanalysis([(seed, &()), (seed, &())]);
        let actual = actor.act_batch_with_costs(&mut lanes).unwrap();
        for (other, charge) in actual.into_rows() {
            assert_eq!(charge, cost);
            assert_eq!(choice, other);
        }
        let estimates = actor.evaluate_action_costs(&queries).unwrap();
        assert_eq!(estimates.estimates().len(), queries.len());
        let mut mass = 0.;
        let mut raw = 0.;
        for (i, ((estimate, charge), m)) in estimates
            .into_rows()
            .zip(&candidates.root().policy)
            .enumerate()
        {
            assert_eq!(estimate.value, choice.info.value.unwrap());
            assert_eq!(estimate.q, m.mean);
            assert_eq!(charge, cost);
            assert_eq!(estimate.probability > 0., candidates.slots().contains(&i));
            let p = actor.action_probability(&(), &choice, &m.action).unwrap();
            assert!((p - estimate.probability).abs() < 1e-14);
            mass += p;
            raw += p * estimate.q;
        }
        assert!((mass - 1.).abs() < 1e-14);
        let value = cost.apply(raw).unwrap();
        assert!(value < raw);
        assert!((value - choice.info.value.unwrap()).abs() < 1e-13);
    }
}

#[test]
fn pooled_halving_reads_all_visits_when_an_action_has_zero_mass() {
    let proposal = Generator::new(|_: &(), rng| u8::from(rng.open01() < 0.5), |_| 0.);
    let dynamics = |_: &(), &a: &u8, rng: &mut Rng| {
        Ok::<_, ()>(Step::terminal((), f64::from(a) + rng.open01()))
    };
    let mut planner = SampledPlanner::repeated_sweep(
        dynamics,
        proposal,
        32,
        sampled::RootSchedule {
            initial_rounds: 1,
            scenarios: sampled::Scenarios::BySlot,
        },
    )
    .unwrap();
    planner.config.simulations = 128;
    for seed in [4, 12, 19] {
        let raw = planner
            .search_halving(&[(Rng::new(seed).next_u64(), &())], 4)
            .unwrap()
            .pop()
            .unwrap();
        let zero = raw
            .root()
            .clone()
            .pooled_by(Pooling::Merge, |a| a)
            .unwrap()
            .policy
            .into_iter()
            .find(|m| m.action == 0)
            .unwrap();
        let winners = raw.retained().pooled_by(Pooling::Merge, |a| a).unwrap();
        assert_eq!(winners.policy.len(), 1);
        for mode in [Pooling::Merge, Pooling::ShareMeans] {
            let mut actor = planner.halving(4).unwrap().pooled_by(mode, |a| a);
            let queries = [Some(&0), Some(&1), None].map(|action| ActionQuery {
                seed,
                observation: &(),
                action,
            });
            let guesses = actor.evaluate_actions(&queries).unwrap();
            assert_eq!(guesses[0].probability, 0.);
            assert!((guesses[0].q - zero.mean).abs() < 1e-14);
            assert_eq!(guesses[1].probability, 1.);
            assert_eq!(guesses[1].q, winners.policy[0].mean);
            let (decision, cost) = actor.act_with_cost(&(), &mut Rng::new(seed)).unwrap();
            assert_eq!(decision.action, 1);
            check_charge(&mut actor, &queries, &guesses, cost);
            assert_eq!(
                guesses[2],
                ActionEstimate::bootstrap(decision.info.value.unwrap())
            );
            assert_eq!(
                actor.evaluate_actions(&[ActionQuery {
                    seed,
                    observation: &(),
                    action: Some(&2)
                }]),
                Err(Error::Target(root::Error::NoDecision))
            );
        }
    }
}

#[test]
fn paired_scores_feed_play_training_and_reanalysis_of_every_surviving_action() {
    let model = Generator::new(|_: &(), rng| rng.open01(), |_| 0.);
    let dynamics =
        |_: &(), &a: &f64, rng: &mut Rng| Ok::<_, ()>(Step::terminal((), a + 10. * rng.open01()));
    let mut planner = SampledPlanner::repeated_sweep(
        dynamics,
        model,
        4,
        sampled::RootSchedule {
            initial_rounds: 1,
            scenarios: sampled::Scenarios::Shared,
        },
    )
    .unwrap();
    planner.target = Rule::Boltzmann(0.5).into();
    planner.play = crate::rl::planning::Play::Mode;
    for budget in 4..13 {
        planner.config.simulations = budget;
        let seed = 21;
        let evidence = planner
            .search_halving(&[(Rng::new(seed).next_u64(), &())], 4)
            .unwrap()
            .pop()
            .unwrap();
        let paired = evidence.paired_estimates().unwrap();
        let expected = labels(&paired, planner.target).unwrap();
        let mut actor = planner.paired_halving(4).unwrap();
        let choice = actor.act(&(), &mut Rng::new(seed)).unwrap();
        let best = paired
            .policy
            .iter()
            .map(|m| m.action)
            .fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(choice.action, best);
        assert_eq!(choice.info, expected);
        let queries: Vec<_> = paired
            .policy
            .iter()
            .map(|m| ActionQuery {
                seed,
                observation: &(),
                action: Some(&m.action),
            })
            .collect();
        let updates = actor.evaluate_actions(&queries).unwrap();
        for ((m, estimate), &(_, p)) in paired.policy.iter().zip(updates).zip(&expected.policy) {
            assert_eq!(estimate.value, expected.value.unwrap());
            assert_eq!(estimate.q, m.mean);
            assert!((estimate.probability - p).abs() < 1e-14);
        }
    }
    planner.config.outcomes = sampled::Widening::ONE;
    assert!(matches!(
        planner.paired_halving(2),
        Err(sampled::Error::InvalidConfig)
    ));
    planner.config.outcomes = sampled::Widening::Always;
    planner.config.schedule.scenarios = sampled::Scenarios::BySlot;
    assert!(matches!(
        planner.paired_halving(2),
        Err(sampled::Error::InvalidConfig)
    ));
}

#[test]
fn a_zero_mass_survivor_uses_the_same_paired_critic_as_the_chosen_action() {
    let candidates = Generator::new(|_: &(), rng| rng.open01(), |_| 0.);
    let dynamics =
        |_: &(), &a: &f64, rng: &mut Rng| Ok::<_, ()>(Step::terminal((), a + 100. * rng.open01()));
    let mut planner = SampledPlanner::repeated_sweep(
        dynamics,
        candidates,
        4,
        sampled::RootSchedule {
            initial_rounds: 1,
            scenarios: sampled::Scenarios::Shared,
        },
    )
    .unwrap();
    planner.config.simulations = 6;
    planner.target = Rule::GREEDY.into();
    planner.play = crate::rl::planning::Play::Mode;
    for seed in 1..=8 {
        let result = planner
            .search_halving(&[(Rng::new(seed).next_u64(), &())], 4)
            .unwrap()
            .pop()
            .unwrap();
        let adjusted = result.paired_estimates().unwrap();
        let mut actor = planner.paired_halving(4).unwrap();
        let play = actor.act(&(), &mut Rng::new(seed)).unwrap();
        let queries = adjusted
            .policy
            .iter()
            .map(|m| ActionQuery {
                seed,
                observation: &(),
                action: Some(&m.action),
            })
            .collect::<Vec<_>>();
        for (estimate, m) in actor
            .evaluate_actions(&queries)
            .unwrap()
            .iter()
            .zip(&adjusted.policy)
        {
            assert_eq!(estimate.value, play.info.value.unwrap());
            assert_eq!(estimate.probability, f64::from(m.action == play.action));
            assert_eq!(estimate.q, m.mean);
            assert!(estimate.q <= estimate.value);
        }
    }
}

#[test]
fn finalists_are_recommended_by_return_even_with_a_partial_last_pass() {
    use std::cell::Cell;
    for (budget, winner) in [(2, 0), (3, 1), (4, 0), (5, 1)] {
        let next = Cell::new(0_u8);
        let proposal = Generator::new(|_: &(), _| next.replace(next.get() ^ 1), |_| 0.);
        let dynamics =
            |_: &(), &a: &u8, _: &mut Rng| Ok::<_, ()>(Step::terminal((), f64::from(a == winner)));
        let mut planner = SampledPlanner::new(dynamics, proposal, budget);
        planner.config.actions = sampled::Widening::Fixed(2.try_into().unwrap());
        planner.config.outcomes = sampled::Widening::Always;
        planner.target = Target::Recommended;
        for scenarios in [sampled::Scenarios::Shared, sampled::Scenarios::BySlot] {
            planner.config.schedule.scenarios = scenarios;
            let seed = 284;
            let mut actor = if scenarios == sampled::Scenarios::Shared {
                planner.paired_halving(2).unwrap()
            } else {
                planner.halving(2).unwrap()
            };
            let estimate = actor
                .evaluate_actions(&[ActionQuery {
                    seed,
                    observation: &(),
                    action: Some(&winner),
                }])
                .unwrap()
                .remove(0);
            let decision = actor.act(&(), &mut Rng::new(seed)).unwrap();
            assert_eq!(
                decision.action, winner,
                "budget={budget} scenarios={scenarios:?}"
            );
            assert_eq!(decision.info.value, Some(1.));
            assert_eq!(decision.info.policy[usize::from(winner)], (winner, 1.));
            assert_eq!([estimate.probability, estimate.value, estimate.q], [1.; 3]);
        }
    }
}
