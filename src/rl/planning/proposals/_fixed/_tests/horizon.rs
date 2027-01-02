//! Compare the bounded adapter with full menus cut off by ModelSearch.

use super::*;
use std::cell::{Cell, RefCell};

#[derive(Default)]
struct Trace {
    stop: Option<u32>,
    predictions: Vec<Vec<u32>>,
    draws: RefCell<Vec<(u32, usize, u64)>>,
    weights: Cell<usize>,
}

impl Proposal<u32> for Trace {
    type Action = usize;
    type Candidate = usize;
    type Parameters = ();
    type Error = &'static str;

    fn predict(
        &mut self,
        states: &[&u32],
        out: &mut Vec<Prediction<()>>,
    ) -> Result<(), Self::Error> {
        self.predictions.push(states.iter().map(|&&s| s).collect());
        out.extend(states.iter().map(|&&depth| Prediction {
            policy: (),
            value: 4. * f64::from(depth),
        }));
        Ok(())
    }

    fn draw(&self, &depth: &u32, _: &(), slot: usize, rng: &mut Rng) -> Result<usize, Self::Error> {
        if self.stop.is_some_and(|limit| depth >= limit) {
            return Err("outside the menu horizon");
        }
        self.draws.borrow_mut().push((depth, slot, rng.next_u64()));
        Ok(slot)
    }

    fn action(&self, slot: usize) -> usize {
        slot
    }

    fn log_weight(&self, _: &u32, _: &(), _: usize) -> f64 {
        self.weights.set(self.weights.get() + 1);
        0.
    }
}

#[test]
fn live_cutoffs_skip_only_the_unused_draws_and_keep_values_and_child_streams() {
    for depth in [1, 2] {
        let horizon = NonZeroU32::new(depth).unwrap();
        for (gamma, lambda, mixed) in [
            (0.5, 1., false),
            (0.5, 0.25, false),
            (0.5, 0.25, true),
            (0.5, 0., false),
            (0., 1., false),
        ] {
            for limit in [1, 3, 32] {
                let step = |&state: &u32, &slot: &usize| {
                    let mut step = Step::new(state + 1, slot as f64);
                    if mixed {
                        match slot {
                            1 => step.end = End::Terminated,
                            2 => step.end = End::Truncated,
                            3 => step.discount = 0.,
                            _ => (),
                        }
                    }
                    Ok::<_, ()>(step)
                };
                let mut model = Candidates::new(slots(4), step, Trace::default());
                model.gamma = gamma;
                model.lambda = lambda;
                let mut planner = Planner::new(model, 32).with_batch_limit(limit);
                planner.spec.root = RootPolicy::Interior;
                planner.config.interior = Interior::Uct { c: 1000. };
                planner.spec.noise = Noise::Zero;
                planner.packet = 4;
                planner.play = Play::Improved;

                // Use the same root seed, but materialize every menu before the
                // ordinary recurrent engine applies its horizon.
                let mut rng = Rng::new(13);
                let mut reference_rng = rng.clone();
                let start = Start {
                    state: &0,
                    seed: reference_rng.next_u64(),
                    remaining: None,
                };
                let obs = Discrete::new(start, [0, 1, 2, 3]);
                let expected = planner
                    .recurrent()
                    .with_horizon(horizon)
                    .act(&obs, &mut reference_rng)
                    .unwrap();
                let reference = std::mem::take(&mut planner.evaluator.model);
                planner.evaluator.model.stop = Some(depth);
                let result = planner
                    .proposed()
                    .with_horizon(horizon)
                    .act(&0, &mut rng)
                    .unwrap();
                assert_eq!(result, expected);
                assert_eq!(rng.state(), reference_rng.state());
                let trace = planner.evaluator.model;
                assert_eq!(trace.predictions, reference.predictions);
                assert!(trace.predictions.iter().all(|batch| batch.len() <= limit));
                let draws = trace.draws.into_inner();
                assert_eq!(trace.weights.get(), draws.len());
                let full = reference.draws.into_inner();
                if depth == 1 && gamma > 0. && lambda > 0. && !mixed {
                    assert_eq!((draws.len(), full.len()), (4, 20));
                }
                if gamma == 0. {
                    assert_eq!(trace.predictions, [vec![0]]);
                } else if lambda > 0. {
                    assert!(full.iter().any(|&(d, _, _)| d == depth));
                }
                assert!(
                    draws
                        .into_iter()
                        .eq(full.into_iter().filter(|&(d, _, _)| d < depth))
                );
            }
        }
    }
}

#[test]
fn an_interior_proposal_failure_still_rejects_the_search_and_preserves_the_rng() {
    let step = |&s: &u32, _: &usize| Ok::<_, ()>(Step::new(s + 1, 0.));
    let trace = Trace {
        stop: Some(1),
        ..Default::default()
    };
    let mut planner = Planner::new(Candidates::new(slots(2), step, trace), 4);
    let mut rng = Rng::new(22);
    let original = rng.state();
    let result = planner
        .proposed()
        .with_horizon(NonZeroU32::new(2).unwrap())
        .act(&0, &mut rng);
    assert_eq!(result, Err(PlanError::Model));
    assert_eq!(rng.state(), original);
    assert_eq!(
        planner.evaluator.last_error(),
        Some(&Error::Proposal("outside the menu horizon"))
    );
    planner
        .proposed()
        .with_horizon(NonZeroU32::MIN)
        .act(&0, &mut rng)
        .unwrap();
    assert!(planner.evaluator.last_error().is_none());
}

// A root that cannot be cloned. Only simulated successors count towards live.
struct Frame<'a> {
    live: &'a Cell<usize>,
    depth: u8,
    invalid: bool,
}

impl Drop for Frame<'_> {
    fn drop(&mut self) {
        if self.depth > 0 {
            self.live.set(self.live.get() - 1);
        }
    }
}

fn advance<'a>(s: &Frame<'a>, &slot: &usize) -> Result<Step<Frame<'a>>, ()> {
    if s.depth == 0 {
        assert_ne!(slot, 0);
    }
    s.live.set(s.live.get() + 1);
    let child = Frame {
        live: s.live,
        depth: s.depth + 1,
        invalid: s.invalid,
    };
    let mut step = Step::new(child, 1.);
    if s.invalid && s.depth > 0 {
        step.end = End::Terminated;
        step.discount = -0.25;
    }
    Ok(step)
}

struct Slots;

impl Proposal<Frame<'_>> for Slots {
    type Action = usize;
    type Candidate = usize;
    type Parameters = ();
    type Error = ();

    fn predict(&mut self, states: &[&Frame<'_>], out: &mut Vec<Prediction<()>>) -> Result<(), ()> {
        out.extend(states.iter().map(|s| Prediction {
            policy: (),
            value: 4. * f64::from(s.depth),
        }));
        Ok(())
    }

    fn draw(&self, _: &Frame<'_>, _: &(), slot: usize, _: &mut Rng) -> Result<usize, ()> {
        Ok(slot)
    }

    fn action(&self, slot: usize) -> usize {
        slot
    }
}

#[test]
fn borrowed_roots_keep_masked_ties_and_release_successors_on_batch_failure() {
    let live = Cell::new(0);
    let root = |invalid| Frame {
        live: &live,
        depth: 0,
        invalid,
    };
    let mut inputs = BatchInput::for_reanalysis([(7, &false), (13, &true)])
        .into_iter()
        .map(|lane| lane.with_observation(root(*lane.observation())))
        .collect::<Vec<_>>();
    let mut model = Candidates::new(slots(3), advance, Slots);
    model.gamma = 0.5;
    let mut planner = Planner::new(model, 8).with_batch_limit(2);
    planner.spec.root = RootPolicy::Interior;
    planner.config.interior = Interior::Uct { c: 0. };
    planner.spec.noise = Noise::Zero;
    planner.spec.exclude = vec![0];
    planner.play = Play::Mode;
    let mut deep = planner.proposed().with_horizon(NonZeroU32::new(2).unwrap());
    assert_eq!(deep.act_batch(&mut inputs), Err(PlanError::Model));
    assert_eq!(live.get(), 0);
    assert_eq!(
        planner.evaluator.last_error(),
        Some(&Error::Search(sampled::Error::InvalidDiscount))
    );
    for (lane, seed) in inputs.iter_mut().zip([7, 13]) {
        assert_eq!(lane.parts().1.state(), Rng::new(seed).state());
    }

    // Both actions tie at 1 + 0.5 * 4. The first unmasked slot wins.
    let mut actor = planner
        .proposed()
        .with_horizon(NonZeroU32::MIN)
        .with_rule(Rule::Argmax);
    let batch = actor.act_batch(&mut inputs).unwrap();
    assert_eq!(live.get(), 0);
    for ((lane, seed), row) in inputs.iter_mut().zip([7, 13]).zip(batch) {
        let (s, stream) = lane.parts();
        let mut rng = Rng::new(seed);
        assert_eq!(actor.act(s, &mut rng).unwrap(), row);
        assert_eq!(rng.state(), stream.state());
        assert_eq!((row.action, row.info.value), (1, Some(3.)));
        let actions = [1, 2];
        let queries = actions.each_ref().map(|a| ActionQuery {
            observation: s,
            action: Some(a),
            seed,
        });
        let estimates = actor.evaluate_actions(&queries).unwrap();
        for (estimate, probability) in estimates.into_iter().zip([1., 0.]) {
            assert_eq!(
                estimate,
                ActionEstimate {
                    value: 3.,
                    q: 3.,
                    probability
                }
            );
        }
        assert_eq!(live.get(), 0);
    }
    assert!(planner.evaluator.last_error().is_none());
}
