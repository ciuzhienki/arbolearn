//! A change of decision boundaries preserves the episode score but can move a bootstrap.

use super::*;
use crate::rl::{EpisodeStart, PerLane, evaluate, evaluate_batch, evaluate_with, select_by_return};

#[derive(Clone)]
struct Task<R> {
    clock: usize,
    rewards: [R; 3],
}

impl<R: Copy> Env for Task<R> {
    type Observation = Obs;
    type Action = usize;
    type Reward = R;
    type Error = Infallible;

    fn reset(&mut self, _: &mut Rng) -> Result<Obs, Infallible> {
        self.clock = 0;
        Ok(at(0))
    }

    fn step(&mut self, &a: &usize, _: &mut Rng) -> Result<Step<Obs, R>, Infallible> {
        let reward = self.rewards[if a == 1 { 2 } else { self.clock }];
        self.clock += 1;
        Ok(if a == 1 || self.clock == 3 {
            Step::terminal(at(self.clock), reward)
        } else {
            Step::new(at(self.clock), reward)
        })
    }
}

fn task() -> Task<f64> {
    Task {
        clock: 0,
        rewards: [2., 3., 4.],
    }
}

fn options() -> Options<Sequences> {
    let mut seq = Sequences::default();
    seq.insert(2, [0, 0]).unwrap();
    Options::new(seq, 0.5, limit(4)).unwrap()
}

fn choose(
    action: usize,
) -> impl FnMut(&Obs, &mut Rng) -> Result<Decision<usize>, Infallible> + Clone {
    move |_, _| Ok(Decision::new(action))
}

#[test]
fn comparing_an_option_to_a_primitive_uses_the_same_score_in_every_evaluator() {
    let make = || {
        options()
            .environment(task(), 17)
            .with_primitive_limit(limit(2))
    };
    let atomic = evaluate(task(), &mut choose(0), 8, 6, 2).unwrap();
    assert_eq!((atomic.mean_reward(), atomic.mean_length()), (5., 2.));
    let scalar = evaluate_with(make(), &mut choose(2), 8, 6, 2, |env, ep, row| {
        assert_eq!(row.next.reward, 3.5);
        assert_eq!(row.next.backup(0.5).apply(4.), 4.5);
        assert_eq!((ep.reward, ep.steps, ep.end), (5., 1, End::Truncated));
        assert_eq!(env.last().unwrap().reward_sum, 5.);
    })
    .unwrap();
    for width in [1, 4, 9] {
        let mut lanes = PerLane::new(|_| choose(2));
        let batch = evaluate_batch(make, &mut lanes, 8, 6, 2, width).unwrap();
        assert_eq!(batch.episodes(), scalar.episodes());
    }
    // Applying the internal discount to the evaluation would select 4 over 3.5.
    let selected =
        select_by_return([1, 2], |&a| evaluate(make(), &mut choose(a), 8, 6, 2)).unwrap();
    assert_eq!(selected.means, [4., 5.]);
    assert_eq!(selected.choice, 2);
    let start = EpisodeStart::sequence(8).next().unwrap();
    for pair in [[2, 1], [2, 2]] {
        let policy = move |_: &Obs, _: &mut Rng| Ok::<_, Infallible>(Decision::new(pair));
        let fork = start.cross(make(), policy, 2).unwrap();
        for (actions, a) in fork.paths.into_iter().zip(pair) {
            for path in actions {
                assert_eq!(path.episode.reward, if a == 2 { 5. } else { 4. });
            }
        }
    }
}

#[test]
fn return_horizons_count_decisions_while_discounts_count_primitives() {
    use crate::rl::{ActionEstimate, ActionQuery, returns::ReturnFit};
    use crate::utility::Backup;

    // Calibrate equal mass on the one- and two-decision estimates.
    let mut fit = ReturnFit::new(limit(2));
    let edge = Backup::identity();
    let sample = fit.freeze().edges([(edge, 0.), (edge, 2.)]).unwrap();
    fit.observe(sample, 1.).unwrap();
    let plan = fit.freeze();

    // Every episode executes [1, 1, 1]. Start the option progressively later.
    // First it is interrupted. Then the time limit allows two steps and one.
    let gamma = 0.5;
    let controller = Script(|c| {
        Some(if c.elapsed == 2 {
            Command::Interrupt
        } else {
            Command::Act(1)
        })
    });
    let options = Options::new(controller, gamma, limit(8)).unwrap();
    let mut runner = Runner::new(options.environment(Counter::default(), 4), 8);
    let rows = [
        (2, 2, Stop::Interrupted),
        (1, 1, Stop::Boundary),
        (1, 1, Stop::Primitive),
        (2, 2, Stop::Boundary),
        (1, 1, Stop::Primitive),
        (1, 1, Stop::Primitive),
        (2, 1, Stop::Boundary),
    ]
    .map(|(action, duration, stop)| {
        let row = runner.step(&mut choose(action)).unwrap();
        let info = runner.env().last().unwrap();
        assert_eq!((info.duration.get(), info.stop), (duration, stop));
        row
    });

    // Counter pays [2, 3, 4] with effective discounts [1/4, 3/8, 1/4].
    let value = |s: &Obs| [0., 8., 16., 32.][s.state];
    let last = 4. + 0.25 * 32.;
    let last_two = 3. + 0.375 * last;
    let full = 2. + 0.25 * last_two;
    let middle = 3. + 0.375 * 16.;
    let two = 2. + 0.25 * middle;
    let one = 2. + 0.25 * 8.;
    let expected = [
        (two, full),
        (last, last),
        (one, full),
        (last_two, last_two),
        (one, two),
        (middle, last_two),
        (last, last),
    ];
    let labels = plan.targets(&rows, gamma, value).unwrap();
    assert_eq!(labels, expected.map(|(a, b)| (a + b) / 2.));
    // All values are dyadic, so a unit shift reveals the exact bootstrap weight.
    let shifted = plan.targets(&rows, gamma, |s| value(s) + 1.).unwrap();
    for (start, (short, long)) in expected.into_iter().enumerate() {
        let forecast = plan.forecast(&rows[start..], gamma, value).unwrap();
        assert!(forecast.estimates().eq([(1, short), (2, long)]));
        assert_eq!(labels[start], forecast.target());
        assert_eq!(forecast.bootstrap(), shifted[start] - labels[start]);
    }

    // With Q = V, Tree Backup halves the correction once at the next
    // decision. A time limit asks for V without an action from the reset.
    let mut queries = Vec::new();
    let mut teacher = |batch: &[ActionQuery<'_, Obs, usize>]| {
        Ok::<Vec<_>, Infallible>(
            batch
                .iter()
                .map(|q| {
                    queries.push((q.observation.state, q.action.copied()));
                    let v = value(q.observation);
                    ActionEstimate {
                        value: v,
                        q: v,
                        probability: 0.5,
                    }
                })
                .collect(),
        )
    };
    let traced = plan
        .reanalyze(&rows, &mut teacher, gamma, 5, None, |_| None)
        .unwrap();
    assert_eq!(
        queries,
        [
            (2, Some(1)),
            (3, None),
            (1, Some(2)),
            (3, None),
            (1, Some(1)),
            (2, Some(2)),
            (3, None),
        ]
    );
    assert_eq!(traced, expected.map(|(a, b)| 0.75 * a + 0.25 * b));
}

#[test]
fn nested_options_and_repeat_keep_the_unrounded_score_across_decisions() {
    let m = 2f64.powi(54);
    let task = Task {
        clock: 0,
        rewards: [
            GeneralSum([m, -m]),
            GeneralSum([1., -1.]),
            GeneralSum([-m, m]),
        ],
    };
    let wrapped = task
        .repeat(limit(2), 0.)
        .unwrap()
        .map_action(|&a: &usize| a)
        .map_observation(std::convert::identity);
    for action in [0, 2] {
        let env = options().environment(wrapped.clone(), 2);
        let report = evaluate(env, &mut choose(action), 2, 3, 4).unwrap();
        assert_eq!(report.mean_reward(), GeneralSum([1., -1.]));
        assert_eq!(report.mean_length(), if action == 0 { 2. } else { 1. });
    }
}

#[test]
fn reward_transformations_define_what_is_scored_and_run_once_per_call() {
    let mut calls = 0;
    let inside = task()
        .map_reward(|x| {
            calls += 1;
            x * 2.
        })
        .repeat(limit(2), 0.5)
        .unwrap();
    let report = evaluate(inside, &mut choose(0), 2, 1, 1).unwrap();
    assert_eq!((report.mean_reward(), calls), (10., 2));

    let outside = task().repeat(limit(2), 0.5).unwrap().map_reward(|x| {
        calls += 1;
        x * 2.
    });
    let report = evaluate(outside, &mut choose(0), 2, 1, 1).unwrap();
    assert_eq!((report.mean_reward(), calls), (7., 3));
}

#[test]
fn nested_decisions_charge_the_discount_once_per_real_step() {
    for gamma in [0., 0.5, 1.] {
        let mut seq = Sequences::default();
        seq.insert(2, [0, 0]).unwrap();
        let mut env = Options::new(seq, gamma, limit(4))
            .unwrap()
            .environment(task().repeat(limit(2), gamma).unwrap(), 17);
        let mut rng = Rng::new(21);
        env.reset(&mut rng).unwrap();
        let row = env.step(&2, &mut rng).unwrap();
        assert_eq!(row.end, End::Terminated);
        assert_eq!(
            row.backup(gamma).apply(100.),
            2. + gamma * (3. + gamma * 4.)
        );
        assert_eq!(env.last().unwrap().reward_sum, 9.);
        assert_eq!((env.elapsed(), env.inner.inner.clock), (2, 3));
    }
}

#[test]
fn the_shared_prefix_keeps_its_low_word_at_the_fork() {
    let m = 2f64.powi(54);
    let env = options().environment(
        Task {
            clock: 0,
            rewards: [m, 1., -m],
        },
        17,
    );
    let policy = |s: &Obs, _: &mut Rng| {
        Ok::<_, Infallible>(Decision::new(if s.state == 0 { [2, 2] } else { [0, 1] }))
    };
    let start = EpisodeStart::sequence(2).next().unwrap();
    let fork = start.cross(env, policy, 3).unwrap();
    assert_eq!(fork.common_steps, 1);
    for path in fork.paths.into_iter().flatten() {
        assert_eq!(path.episode.reward, 1.);
    }
}

#[test]
fn potential_on_the_decision_uses_its_own_reward() {
    let env = task()
        .repeat(limit(2), 0.5)
        .unwrap()
        .shape_reward(0.5, |s| if s.state == 0 { 4. } else { 8. })
        .unwrap();
    let report = evaluate(env, &mut choose(0), 17, 1, 1).unwrap();
    assert_eq!(report.mean_reward(), 3.5 + 0.25 * 8. - 4.);
}

#[test]
fn repetition_rejects_an_overflowing_score_even_if_discounted_reward_fits() {
    use crate::rl::wrappers::RepeatError;
    let mut env = task()
        .map_reward(|_| f64::MAX)
        .repeat(limit(2), 0.)
        .unwrap();
    let mut rng = Rng::new(17);
    env.reset(&mut rng).unwrap();
    assert_eq!(
        env.step(&0, &mut rng),
        Err(RepeatError::Return(returns::Error::NonFinite))
    );
    assert_eq!(env.step_reward_sum(), None);
}

#[test]
fn a_large_reward_survives_a_product_of_live_primitive_discounts() {
    let small = 2f64.powi(-600);
    let payoff = 2f64.powi(1000);
    for (gamma, discount) in [(1., small), (small, 1.), (2f64.powi(-150), 2f64.powi(-450))] {
        let mut options = plans(gamma, 3);
        let mut rows = Vec::new();
        let out = options
            .run(Input::new(at(0), 3, 0), |s, &action| {
                let next = if s.state == 2 {
                    Step::terminal(at(3), payoff)
                } else {
                    Step {
                        discount,
                        ..Step::new(at(s.state + 1), 0.)
                    }
                };
                rows.push(crate::rl::Transition {
                    observation: s.clone(),
                    action,
                    info: (),
                    next: next.clone(),
                });
                Ok::<_, Infallible>(next)
            })
            .unwrap();
        let reverse = returns::lambda_returns(&rows, gamma, 1., |_| panic!()).unwrap();
        assert_eq!(out.next.reward, 2f64.powi(-200));
        assert_eq!(out.next.reward, reverse[0]);
        assert_eq!(out.info.reward_sum, payoff);
        assert_eq!(out.info.duration.get(), 3);
        assert_eq!(out.info.stop, Stop::Boundary);
        assert_eq!(out.next.discount, 0.);
    }
}

#[test]
fn ordinary_task_and_agent_discounts_keep_their_original_order() {
    let (gamma, d) = (0.97, 0.9);
    let out = plans(gamma, 3)
        .run(Input::new(at(0), 3, 0), |s, _| {
            Ok::<_, Infallible>(Step {
                discount: d,
                ..Step::new(at(s.state + 1), f64::from(s.state == 2))
            })
        })
        .unwrap();
    let weight = d * gamma * d * gamma;
    assert_eq!(out.next.reward, weight);
    assert_eq!(out.next.discount, weight * d);
}

#[test]
fn the_first_primitive_uses_its_own_rounded_effective_discount() {
    let payoff = 2f64.powi(1023);
    let tiny = f64::from_bits(1);
    for (gamma, d) in [(0.5, tiny), (0.75, tiny), (tiny, 0.5), (tiny, 0.75)] {
        let first = Step {
            discount: d,
            ..Step::new(at(1), 0.)
        };
        let mut options = plans(gamma, 2);
        let out = options
            .run(Input::new(at(0), 2, 0), |s, _| {
                Ok::<_, Infallible>(if s.state == 0 {
                    first.clone()
                } else {
                    Step::new(at(2), payoff)
                })
            })
            .unwrap();
        assert_eq!(out.next.reward, first.backup(gamma).apply(payoff));
        assert_eq!(out.info.reward_sum, payoff);
        assert_eq!(out.next.end, End::Continuing);
    }
}
