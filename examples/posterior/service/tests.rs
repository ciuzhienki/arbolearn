use super::*;
use arbolearn::model::{Evaluator, Input, Prediction, Transition};
use arbolearn::rl::planning::Measured;
use std::panic::{AssertUnwindSafe, catch_unwind};

type Observation = Discrete<usize, usize>;

#[derive(Default, Clone, Copy)]
enum Fault {
    #[default]
    None,
    Root,
    Short,
    Excess,
    Nan,
    Large,
    Panic,
}

#[derive(Default)]
struct Probe {
    fault: Fault,
    seen: Vec<usize>,
    calls: Vec<usize>,
    handles: Vec<usize>,
}

fn q(a: usize) -> f64 {
    (a % 9) as f64 * 0.25 - 1.0
}

fn mass(a: usize, score: f64) -> u64 {
    assert_eq!(score, q(a));
    5u64.checked_add_signed((score * 4.) as i64).unwrap()
}

fn prior(_: &Observation, a: usize) -> u64 {
    1 + (a as u64 % 11)
}

impl Model<usize, usize> for Probe {
    type Utility = f64;
    type Handle = usize;

    fn initial(&mut self, obs: &[&Observation], out: &mut Vec<Prediction<usize, usize, f64>>) {
        assert_eq!(obs.len(), 1);
        self.seen.clone_from(&obs[0].actions);
        let mut actions = self.seen.clone();
        actions.reverse();
        actions.push(if matches!(self.fault, Fault::Root) {
            actions[0]
        } else {
            101
        });
        self.handles.push(0);
        out.push(Prediction::Decision {
            handle: 0,
            player: 0,
            value: 0.,
            priors: vec![1.; actions.len()],
            actions,
        });
    }

    fn release(&mut self, h: usize) {
        let i = self.handles.iter().position(|&own| own == h).unwrap();
        self.handles.swap_remove(i);
    }
}

impl Evaluator<usize, usize, f64> for Probe {
    fn evaluate(
        &mut self,
        batch: &[&Input<usize, usize>],
        out: &mut Vec<Transition<usize, usize, f64>>,
    ) {
        for input in batch {
            assert_eq!(input.parent, 0);
            assert!(self.handles.contains(&0));
            let a = input.action;
            self.calls.push(a);
            let value = match self.fault {
                Fault::Nan => f64::NAN,
                Fault::Large => 2.,
                _ => q(a),
            };
            self.handles.push(a + 1);
            out.push(Transition {
                reward: 0.,
                discount: 1.,
                child: Prediction::Chance {
                    handle: a + 1,
                    value,
                    outcomes: vec![(0, 1.)],
                },
            });
            if matches!(self.fault, Fault::Panic) {
                panic!("injected callback failure");
            }
        }
        match self.fault {
            Fault::Short => {
                let edge = out.pop().unwrap();
                self.release(*edge.child.handle().unwrap());
            }
            Fault::Excess => out.push(Transition {
                reward: 0.,
                discount: 1.,
                child: Prediction::Terminal(0.),
            }),
            _ => {}
        }
    }
}

fn obs() -> Observation {
    Discrete::new(77, (0..71).map(|i| (i * 17 + 12) % 71).collect::<Vec<_>>())
}

fn planner(fault: Fault, limit: usize) -> Planner<Measured<Probe>, usize> {
    let mut p = Planner::new(
        Measured::new(Probe {
            fault,
            ..Probe::default()
        }),
        64,
    )
    .with_batch_limit(limit);
    p.spec.exclude = vec![3, 7, 67, 95];
    p
}

#[test]
fn fixed_paid_union_respects_the_original_observation_and_batch_limits() {
    let root = obs();
    let live: Vec<_> = root
        .actions
        .iter()
        .copied()
        .filter(|a| ![3, 7, 67].contains(a))
        .collect();
    let weights: Vec<_> = live.iter().map(|&a| prior(&root, a)).collect();
    for seed in 0..128 {
        let mut reference = Rng::new(seed);
        let mut next = || reference.next_u64();
        let request = Plan::draw(&weights, 1, 9, 4, &mut next).unwrap();
        let paid: Vec<_> = request.needs().iter().map(|&i| live[i]).collect();
        let replies: Vec<_> = paid.iter().map(|&a| mass(a, q(a))).collect();
        let draws = request.finish(&replies, &mut next).unwrap();
        let mut first = None;
        for limit in [1, 3, usize::MAX] {
            let mut planner = planner(Fault::None, limit);
            let mut teacher = Teacher {
                planner: &mut planner,
                prior,
                bounds: (1, 9),
                multiplier: mass,
            };
            let mut rng = Rng::new(seed);
            let result = teacher.act(&root, &mut rng).unwrap();
            assert_eq!(rng, reference);
            assert_eq!(planner.spec.exclude, [3, 7, 67, 95]);
            let probe = &planner.evaluator.inner;
            assert_eq!(probe.seen, root.actions);
            assert_eq!(probe.calls, paid);
            assert!(probe.handles.is_empty());
            let counts = planner.evaluator.counts();
            assert_eq!((counts.initial_rows, counts.initial_batches), (1, 1));
            assert_eq!(counts.recurrent_rows, paid.len());
            assert_eq!(counts.recurrent_batches, paid.len().div_ceil(limit));
            for (reply, &i) in result.info.draws.iter().zip(&draws) {
                assert_eq!(reply.action, paid[i]);
                assert_eq!(reply.multiplier, replies[i]);
                assert_eq!(reply.score, q(paid[i]));
            }
            assert_eq!(result.action, paid[draws[0]]);
            let scores = paid.iter().map(|&i| q(i));
            let lo = scores.clone().reduce(f64::min).unwrap();
            let hi = scores.reduce(f64::max).unwrap();
            assert!((lo - 1e-12..=hi + 1e-12).contains(&result.info.value));
            assert_eq!(
                first.get_or_insert_with(|| result.info.value.to_bits()),
                &result.info.value.to_bits()
            );
        }
    }
}

#[test]
fn bad_prediction_incomplete_reply_and_unwind_restore_mask_stream_and_handles() {
    for fault in [
        Fault::Root,
        Fault::Short,
        Fault::Excess,
        Fault::Nan,
        Fault::Large,
        Fault::Panic,
    ] {
        let mut planner = planner(fault, 4);
        let mut rng = Rng::new(9941);
        let mut teacher = Teacher {
            planner: &mut planner,
            prior,
            bounds: (1, 9),
            multiplier: mass,
        };
        let result = catch_unwind(AssertUnwindSafe(|| teacher.act(&obs(), &mut rng)));
        if matches!(fault, Fault::Panic) {
            assert!(result.is_err());
        } else {
            assert!(result.unwrap().is_err());
        }
        assert_eq!(planner.spec.exclude, [3, 7, 67, 95]);
        assert_eq!(rng, Rng::new(9941));
        assert!(planner.evaluator.inner.handles.is_empty());
        if matches!(fault, Fault::Root) {
            assert_eq!(planner.evaluator.counts().recurrent_rows, 0);
        }
    }
}

#[test]
fn no_action_bad_prior_and_bad_multiplier_are_transactional() {
    let mut planner = planner(Fault::None, 2);
    let mut rng = Rng::new(27);
    let mut teacher = Teacher {
        planner: &mut planner,
        prior: |_: &Observation, _: usize| 0,
        bounds: (1, 9),
        multiplier: mass,
    };
    assert_eq!(
        teacher.act(&Discrete::new(0, [7]), &mut rng),
        Err(PlanError::NoAction)
    );
    assert_eq!(teacher.act(&obs(), &mut rng), Err(PlanError::InvalidPolicy));
    assert_eq!(planner.evaluator.counts().initial_rows, 0);
    let mut bad = Teacher {
        planner: &mut planner,
        prior,
        bounds: (1, 9),
        multiplier: |_, _| 10,
    };
    assert_eq!(bad.act(&obs(), &mut rng), Err(PlanError::InvalidPolicy));
    assert!(planner.evaluator.inner.handles.is_empty());
    assert_eq!(planner.spec.exclude, [3, 7, 67, 95]);
    assert_eq!(rng, Rng::new(27));
}

#[test]
fn constant_scores_survive_roundoff_at_both_payoff_bounds() {
    use arbolearn::rl::planning::ActionValues;
    for (n, low, high, seed) in [(6, 1, 3, 22), (8, 6_171_993, 45_605_201, 0)] {
        for constant in [1., -1., 0.37] {
            let model = ActionValues::new(|_: &(), _: usize| constant);
            let mut planner = Planner::new(model, 0);
            let mut teacher = Teacher {
                planner: &mut planner,
                prior: |_: &Discrete<(), usize>, _: usize| 1,
                bounds: (low, high),
                multiplier: |_, _| low,
            };
            let root = Discrete::new((), (0..n).collect::<Vec<_>>());
            let result = teacher.act(&root, &mut Rng::new(seed)).unwrap();
            assert_eq!(result.info.value, constant);
        }
    }
}

#[test]
fn reject_substantial_excursions_even_inside_the_unit_interval() {
    use sampler::value::bounded;
    let scores = [-0.5, 0.25, -0.1];
    for x in [-0.500_000_1, 0.250_001, f64::INFINITY, f64::NAN] {
        assert!(bounded(x, &scores).is_err());
    }
    assert_eq!(bounded(-0.5 - 1e-13, &scores), Ok(-0.5));
    assert_eq!(bounded(0.25 + 1e-13, &scores), Ok(0.25));
}

#[test]
fn direct_scores_check_order_and_rng_before_delivery() {
    for mode in 0..4 {
        let mut stream = Rng::new(407);
        let result = four(&[4, 3, 8], &[5, 2, 7], (1, 9), &mut stream, mass, |paid| {
            let mut values: Vec<_> = paid
                .iter()
                .map(|&i| {
                    let a = [4, 3, 8][i];
                    (a, q(a))
                })
                .collect();
            match mode {
                0 => values[0].0 = 100,
                1 => {
                    values.pop();
                }
                2 => values[0].1 = f64::NAN,
                _ => return Err(PlanError::Model),
            }
            Ok(values)
        });
        assert!(result.is_err());
        assert_eq!(stream, Rng::new(407));
    }
}

#[test]
fn training_records_the_first_word_and_keeps_the_original_tape() {
    use arbolearn::rl::control::Collector;
    let obs = obs();
    let weights: Vec<_> = obs.actions.iter().map(|&a| prior(&obs, a)).collect();
    for seed in 0..96 {
        let mut p = planner(Fault::None, 3);
        p.spec.exclude.clear();
        let mut rng = Rng::new(seed);
        let original = Teacher {
            planner: &mut p,
            prior,
            bounds: (1, 9),
            multiplier: mass,
        }
        .act(&obs, &mut rng)
        .unwrap();
        let mut recorded = Rng::new(seed);
        let mut other = planner(Fault::None, 3);
        other.spec.exclude.clear();
        let teacher = Teacher {
            planner: &mut other,
            prior,
            bounds: (1, 9),
            multiplier: mass,
        };
        let result = Collector::new(ForTraining::new(teacher))
            .act(&obs, &mut recorded)
            .unwrap();
        let info = result.info.targets;
        assert_eq!(result.action, original.action);
        assert_eq!(info.draws, original.info.draws);
        assert_eq!(info.training.value.to_bits(), original.info.value.to_bits());
        assert_eq!(recorded, rng);
        assert_eq!(p.evaluator.inner.calls, other.evaluator.inner.calls);
        assert_eq!(p.evaluator.counts(), other.evaluator.counts());
        assert_eq!(
            Some(result.info.probability),
            info.context.probability(&result.action)
        );
        let probs: Vec<_> = obs
            .actions
            .iter()
            .map(|a| info.context.probability(a).unwrap())
            .collect();
        assert!((probs.iter().sum::<f64>() - 1.).abs() < 1e-13);
        assert!(probs.contains(&0.));
        assert!(result.info.probability > 0.);
        let student = vec![1. / weights.len() as f64; weights.len()];
        let g = info.training.logit_gradient(&weights, &student).unwrap();
        assert!(g.iter().sum::<f64>().abs() < 1e-12);
    }
}

#[test]
fn exploration_uses_the_executed_action_even_outside_the_first_list() {
    use arbolearn::rl::control::{Collector, EpsilonGreedy};
    let obs = obs();
    let mut outside = 0;
    for seed in 0..128 {
        let mut p = planner(Fault::None, 4);
        p.spec.exclude.clear();
        let teacher = Teacher {
            planner: &mut p,
            prior,
            bounds: (1, 9),
            multiplier: mass,
        };
        let mut actor = Collector::new(
            ForTraining::new(teacher).with_exploration(EpsilonGreedy::new(0.25).unwrap()),
        );
        let result = actor.act(&obs, &mut Rng::new(seed)).unwrap();
        let info = &result.info.targets;
        let conditional = info.context.probability(&result.action).unwrap();
        assert_eq!(
            result.info.probability,
            0.75 * conditional + 0.25 / obs.actions.len() as f64
        );
        if conditional == 0. {
            assert_ne!(info.draws[0].action, result.action);
            outside += 1;
        }
    }
    assert!(outside > 0);
}

#[test]
fn training_rejects_hidden_exclusions_and_restores_the_stream_on_error() {
    use arbolearn::rl::control::Collector;
    let obs = obs();
    for masked in [true, false] {
        let mut p = planner(if masked { Fault::None } else { Fault::Nan }, 2);
        if !masked {
            p.spec.exclude.clear();
        }
        let saved = p.spec.exclude.clone();
        let teacher = Teacher {
            planner: &mut p,
            prior,
            bounds: (1, 9),
            multiplier: mass,
        };
        let mut rng = Rng::new(300);
        assert!(
            Collector::new(ForTraining::new(teacher))
                .act(&obs, &mut rng)
                .is_err()
        );
        assert_eq!(rng, Rng::new(300));
        assert_eq!(p.spec.exclude, saved);
        assert!(p.evaluator.inner.handles.is_empty());
        assert_eq!(p.evaluator.counts().initial_rows, usize::from(!masked));
    }
}

#[test]
fn mix_before_rounding_a_positive_but_unrepresentable_mass() {
    use arbolearn::rl::{control::Collector, planning::ActionValues};
    let h = 1 + (1_u64 << 60);
    for (n, seed, originals, replacement) in
        [(19, 20, [12, 5, 3, 0], 3), (64, 2, [36, 16, 58, 43], 29)]
    {
        let obs = Discrete::new(0usize, (0..n).collect::<Vec<usize>>());
        let mut planner = Planner::new(ActionValues::new(|_: &usize, _: usize| 0.), 0);
        let teacher = ForTraining::new(Teacher {
            planner: &mut planner,
            prior: |_: &Observation, _| 1,
            bounds: (1, h),
            multiplier: |_, _| h - 1,
        });
        let e = EpsilonGreedy::new(0.25).unwrap();
        let mut stream = Rng::new(seed);
        // A generic collector has to round the conditional probability before mixing.
        let mut outer = Collector::new(teacher).with_exploration(e);
        assert!(outer.act(&obs, &mut stream).is_err());
        assert_eq!(stream, Rng::new(seed));
        let original = outer.policy.act(&obs, &mut Rng::new(seed)).unwrap();
        let mut actor = Collector::new(outer.policy.with_exploration(e));
        let result = actor.act(&obs, &mut stream).unwrap();
        assert_eq!(result.action, replacement);
        let info = &result.info.targets;
        assert_eq!(info.draws.map(|s| s.action), originals);
        assert_eq!(info.context.probability(&replacement), None);
        assert_eq!(result.info.probability, 0.25 / n as f64);

        assert_eq!(info.training, original.info.training);
        let mut impossible = Collector::new(
            actor
                .policy
                .with_exploration(EpsilonGreedy::new(f64::from_bits(1)).unwrap()),
        );
        let saved = stream.clone();
        assert!(impossible.act(&obs, &mut stream).is_err());
        assert_eq!(saved, stream);
    }
}

#[test]
fn coupled_play_uses_the_same_model_rows_and_records_the_coin() {
    use arbolearn::rl::control::Collector;
    let mut changes = 0;
    let obs = obs();
    for seed in 0..128 {
        let run = |coupled: bool, epsilon| {
            let mut p = planner(Fault::None, 7);
            p.spec.exclude.clear();
            let setting = ForTraining::new(Teacher {
                planner: &mut p,
                prior,
                bounds: (1, 9),
                multiplier: mass,
            })
            .with_exploration(EpsilonGreedy::new(epsilon).unwrap());
            let policy = if coupled {
                setting.with_coupling()
            } else {
                setting
            };
            let mut actor = Collector::new(policy);
            let decision = actor.act(&obs, &mut Rng::new(seed)).unwrap();
            (decision, p.evaluator.inner.seen)
        };
        let (base, expected) = run(false, 0.);
        let (result, seen) = run(true, 0.);
        assert_eq!(seen, expected);
        let info = &result.info.targets;
        assert_eq!(info.training, base.info.targets.training);
        assert_eq!(info.draws, base.info.targets.draws);
        assert_eq!(info.gain, base.info.targets.gain);
        assert!(info.gain >= 0.);
        let first = info.reference;
        let other = info.draws[0];
        assert!(q(result.action) >= first.score);
        let up = if other.multiplier > first.multiplier {
            (9 * (other.multiplier - first.multiplier)) as f64
                / ((9 - first.multiplier) * other.multiplier) as f64
        } else {
            0.
        };
        let probability = |a| {
            if a == first.action {
                1. - up
            } else if a == other.action {
                up
            } else {
                0.
            }
        };
        assert!((result.info.probability - probability(result.action)).abs() < 1e-15);
        changes += usize::from(result.action != first.action);
        let (mixed, seen) = run(true, 0.25);
        assert_eq!(seen, expected);
        let real = 0.75 * probability(mixed.action) + 0.25 / obs.actions.len() as f64;
        assert!((real - mixed.info.probability).abs() < 1e-15);
        assert_eq!(info.training, mixed.info.targets.training);
    }
    assert!(changes > 0);
}
