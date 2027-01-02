use super::*;
use std::{cell::Cell, rc::Rc};

#[derive(Debug, PartialEq)]
struct State {
    index: usize,
    copies: Rc<Cell<usize>>,
}

impl Clone for State {
    fn clone(&self) -> Self {
        self.copies.set(self.copies.get() + 1);
        Self {
            index: self.index,
            copies: Rc::clone(&self.copies),
        }
    }
}

#[derive(Default)]
struct Timeline {
    completed: usize,
    reject_fourth: bool,
    copies: Rc<Cell<usize>>,
}

impl Timeline {
    fn observe(&self) -> Discrete<State, usize> {
        let state = State {
            index: self.completed,
            copies: Rc::clone(&self.copies),
        };
        Discrete::new(state, [0, 1])
    }
}

impl Env for Timeline {
    type Observation = Discrete<State, usize>;
    type Action = usize;
    type Reward = f64;
    type Error = &'static str;

    fn reset(&mut self, _: &mut Rng) -> Result<Self::Observation, Self::Error> {
        self.completed = 0;
        Ok(self.observe())
    }

    fn step(&mut self, _: &usize, _: &mut Rng) -> Result<Step<Self::Observation>, Self::Error> {
        if self.completed == 3 && self.reject_fourth {
            return Err("refused");
        }
        self.completed += 1;
        let mut row = Step::new(self.observe(), 1.);
        if self.completed == 4 {
            row.discount = 2.;
        }
        Ok(row)
    }
}

#[test]
fn elapsed_counts_completed_steps_even_when_the_option_returns_no_outcome() {
    for (reject_fourth, completed, error) in [
        (true, 3, Error::Dynamics("refused")),
        (false, 4, Error::Return(returns::Error::InvalidDiscount)),
    ] {
        let inner = Timeline {
            reject_fourth,
            ..Timeline::default()
        };
        let mut env = plans(0.5, 8).environment(inner, 17);
        let mut rng = Rng::new(3);
        env.reset(&mut rng).unwrap();
        env.step(&0, &mut rng).unwrap();
        assert_eq!(env.elapsed(), 1);
        assert_eq!(env.step(&4, &mut rng), Err(error));
        assert!(env.primitive_observation().is_none());
        assert_eq!(env.options.work().environment_steps, 4);
        assert_eq!(env.inner.completed, completed);
        assert_eq!(env.elapsed(), completed);
        assert!(env.last().is_none());
        assert_eq!(env.step(&0, &mut rng), Err(Error::NeedsReset));
        assert_eq!(env.elapsed(), completed);
        env.reset(&mut rng).unwrap();
        assert_eq!(env.elapsed(), 0);
    }
}

#[test]
fn primitives_and_option_offers_stay_separate_across_rejection_and_reset() {
    let mut env = plans(0.5, 8).environment(Counter::default(), 7);
    let mut rng = Rng::new(9);
    assert!(env.primitive_observation().is_none());
    let visible = env.reset(&mut rng).unwrap();
    assert_eq!(visible.actions, [0, 1, 2, 3, 4]);
    assert_eq!(env.primitive_observation(), Some(&at(0)));
    let before = rng.clone();
    for _ in 0..2 {
        assert_eq!(env.step(&9, &mut rng), Err(Error::Unavailable { lane: 0 }));
        assert_eq!(env.primitive_observation(), Some(&at(0)));
        assert_eq!(rng, before);
    }
    let step = env.step(&2, &mut rng).unwrap();
    assert_eq!(env.elapsed(), 2);
    assert_eq!(env.primitive_observation(), Some(&at(2)));
    assert_eq!(step.observation.actions, visible.actions);
    let last = env.step(&0, &mut rng).unwrap();
    assert_eq!(last.end, End::Truncated);
    assert_eq!(last.observation.actions, visible.actions);
    assert!(env.primitive_observation().is_none());
    env.reset(&mut rng).unwrap();
    assert_eq!(env.primitive_observation(), Some(&at(0)));
}

#[test]
fn a_failed_followup_command_does_not_charge_an_unissued_primitive() {
    let controller = Script(|call| Some(Command::Act(if call.elapsed == 0 { 1 } else { 9 })));
    let mut env = Options::new(controller, 0.5, limit(8))
        .unwrap()
        .environment(Counter::default(), 17);
    let mut rng = Rng::new(3);
    env.reset(&mut rng).unwrap();
    assert_eq!(env.step(&2, &mut rng), Err(Error::Unavailable { lane: 0 }));
    assert_eq!(env.options.work().controller_queries, 2);
    assert_eq!(env.options.work().environment_steps, 1);
    assert_eq!(env.inner.0, 1);
    assert_eq!(env.elapsed(), 1);
    assert!(env.last().is_none());
}

#[test]
fn truncation_returns_the_final_observation_without_copying_it_for_a_future_step() {
    let mut env = plans(0.5, 8)
        .environment(Timeline::default(), 17)
        .with_primitive_limit(limit(2));
    let mut rng = Rng::new(3);
    env.reset(&mut rng).unwrap();
    let before = env.inner.copies.get();
    let row = env.step(&4, &mut rng).unwrap();
    assert_eq!(row.end, End::Truncated);
    assert_eq!(row.observation.state.index, 2);
    assert_eq!(row.observation.actions, [0, 1, 2, 3, 4]);
    assert_eq!(row.backup(0.5).apply(8.), 3.5);
    assert_eq!(env.elapsed(), 2);
    assert_eq!(env.last().unwrap().reward_sum, 2.);
    assert_eq!(env.inner.copies.get(), before);
    assert_eq!(env.step(&0, &mut rng), Err(Error::NeedsReset));
}

// Simulation owns its input. Neither the requested primitive nor a policy command needs `Clone`.
#[derive(Debug, PartialEq, Eq)]
struct Action(usize);

type View = Discrete<usize, Action>;

struct Pair;

impl Controller<usize, Action> for Pair {
    type Error = Infallible;

    fn offer(&self, _: &View, out: &mut Vec<Action>) {
        out.push(Action(2));
    }

    fn commands(
        &mut self,
        calls: &[Call<'_, usize, Action>],
        out: &mut Vec<Command<Action>>,
    ) -> Result<(), Self::Error> {
        out.extend(calls.iter().map(|call| match call.elapsed {
            0 | 1 => Command::Act(Action(call.elapsed)),
            _ => Command::Finish,
        }));
        Ok(())
    }
}

#[test]
fn move_only_actions_work_in_scalar_and_mixed_simulation() {
    let view = |s| View::new(s, [Action(0), Action(1)]);
    let choice = |id| Input::new(view(0), Action(id), 7);
    let dynamics =
        |s: &View, a: &Action| Ok::<_, Infallible>(Step::new(view(s.state + 1), (1 + a.0) as f64));
    let mut scalar = Options::new(Pair, 0.5, limit(8)).unwrap();
    let reference = [0, 2, 1].map(|id| scalar.run(choice(id), dynamics).unwrap());
    let mut batch = Options::new(Pair, 0.5, limit(8)).unwrap();
    let rows = batch
        .run_batch([0, 2, 1].map(choice), |requests, out| {
            for q in requests {
                out.push(dynamics(q.observation, q.action)?);
            }
            Ok::<_, Infallible>(())
        })
        .unwrap();
    assert_eq!(rows, reference);
    let pair = rows.get(1).unwrap();
    assert_eq!(pair.info.duration.get(), 2);
    assert_eq!(pair.info.reward_sum, 3.);
    assert_eq!(pair.next.reward, 2.);
    assert_eq!(batch.work().environment_steps, 4);
    assert_eq!(batch.work().dynamics_batches, 2);
}

fn simulate(requests: &[Request<'_, usize>], out: &mut Vec<Step<Obs>>) -> Result<(), Infallible> {
    for q in requests {
        out.push(step(q.observation, q.action)?);
    }
    Ok(())
}

#[test]
fn every_work_bound_is_attainable_including_empty_and_singleton_batches() {
    for mask in 0..16 {
        let mut options = Options::new(Script(|_| Some(Command::Act(0))), 0.5, limit(4)).unwrap();
        let inputs = [
            Input::new(at(0), 1, 5),
            Input::new(at(0), 2, 6).with_limit(limit(1)),
            Input::new(at(0), 2, 7)
                .with_limit(limit(4))
                .with_remaining(limit(3)),
            Input::new(at(0), 2, 8).with_limit(limit(9)),
        ]
        .into_iter()
        .enumerate()
        .filter_map(|(i, row)| (mask & (1 << i) != 0).then_some(row))
        .collect::<Vec<_>>();
        let bound = options.work_bound(&inputs).unwrap();
        assert_eq!(options.work(), Work::default());
        if mask == 15 {
            assert_eq!(
                bound,
                Work {
                    decisions: 4,
                    environment_steps: 9,
                    controller_queries: 8,
                    controller_batches: 4,
                    dynamics_batches: 4,
                }
            );
        }
        options.run_batch(inputs, simulate).unwrap();
        assert_eq!(options.work(), bound, "{mask}");
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn a_full_width_reservation_cannot_silently_saturate() {
    let options = Options::new(Script(|_| Some(Command::Act(0))), 1., NonZeroUsize::MAX).unwrap();
    let long = Input::new(at(0), 2, 1);
    let bound = options.work_bound(std::slice::from_ref(&long)).unwrap();
    assert_eq!(bound.environment_steps, u64::MAX);
    assert_eq!(bound.controller_queries, u64::MAX);
    for action in [0, 2] {
        let short = Input::new(at(0), action, 2).with_remaining(limit(1));
        assert_eq!(options.work_bound(&[long.clone(), short.clone()]), None);
        let fits = long.clone().with_limit(limit(usize::MAX - 1));
        assert_eq!(
            options
                .work_bound(&[fits, short])
                .unwrap()
                .environment_steps,
            u64::MAX
        );
    }
}

#[test]
fn a_shared_budget_can_spend_a_refund_after_the_final_controller_queries() {
    use crate::root::Reservation;
    use std::num::NonZeroU64;
    // One unit per scheduled decision, controller query, and primitive request.
    let price = |w: Work| {
        NonZeroU64::new(
            w.decisions
                .checked_add(w.controller_queries)?
                .checked_add(w.environment_steps)?,
        )
    };
    let actor = Script(|call| {
        Some(match (call.lane, call.elapsed) {
            (1, 1) => Command::Finish,
            (2, 1) => Command::Interrupt,
            _ => Command::Act(0),
        })
    });
    let mut options = Options::new(actor, 0.5, limit(4)).unwrap();
    let inputs = [
        Input::new(at(0), 0, 7),
        Input::new(at(0), 2, 8),
        Input::new(at(0), 2, 9).with_remaining(limit(3)),
        Input::new(at(0), 2, 10).with_limit(limit(2)),
    ];
    let quote = options.work_bound(&inputs).and_then(price).unwrap();
    assert_eq!(quote.get(), 4 + 9 + 10);
    let mut remaining = 23;
    let job = Reservation::charge(&mut remaining, quote).unwrap();
    assert_eq!(job.cost(), quote);
    let rows = options.run_batch(inputs, simulate).unwrap();
    assert_eq!(rows[1].info.stop, Stop::Finished);
    assert_eq!(rows[2].info.stop, Stop::Interrupted);
    let used = options.work();
    assert_eq!((used.controller_queries, used.environment_steps), (6, 5));
    let charged = price(used).unwrap();
    assert_eq!(charged.get(), 15);
    assert_eq!(job.settle(charged), Some(8));
    assert_eq!(remaining, 8);
    let primitives = [0, 1, 0, 1].map(|a| Input::new(at(0), a, 11));
    let cost = options.work_bound(&primitives).and_then(price).unwrap();
    let next = Reservation::charge(&mut remaining, cost).unwrap();
    assert_eq!(next.cost().get(), 8);
    options.run_batch(primitives, simulate).unwrap();
    assert_eq!(options.work().environment_steps - used.environment_steps, 4);
    assert_eq!(options.work().controller_queries, used.controller_queries);
    let extra = price(options.work()).unwrap().get() - charged.get();
    assert_eq!(next.settle(NonZeroU64::new(extra).unwrap()), Some(0));
    assert_eq!(remaining, 0);
}
