use super::*;
use crate::rl::{
    End, Policy,
    planning::{Deterministic, OneStep, Planner},
    reanalyze,
};
use crate::rng::Rng;
use crate::search::Noise;

type Obs = Discrete<u8, u8>;

#[derive(Default)]
struct Actor {
    batches: Vec<Vec<u8>>,
    weights: Option<Vec<f64>>,
}

impl Proposal<Obs> for Actor {
    type Action = u8;
    type Candidate = u8;
    type Parameters = Vec<f64>;
    type Error = &'static str;
    fn predict(
        &mut self,
        states: &[&Obs],
        out: &mut Vec<Prediction<Vec<f64>>>,
    ) -> Result<(), Self::Error> {
        self.batches
            .push(states.iter().map(|obs| obs.state).collect());
        for obs in states {
            if obs.state == 9 {
                return Err("predict");
            }
            out.push(Prediction {
                value: f64::from(obs.state),
                policy: self
                    .weights
                    .clone()
                    .unwrap_or_else(|| vec![1.; obs.actions.len()]),
            });
        }
        Ok(())
    }
    fn draw(&self, _: &Obs, _: &Vec<f64>, _: usize, _: &mut Rng) -> Result<u8, Self::Error> {
        panic!("enumeration must not sample")
    }
    fn action(&self, _: u8) -> u8 {
        panic!("an enumerated action is already physical")
    }
}

fn step(&state: &u8, action: u8) -> Result<Step<Obs>, &'static str> {
    let obs = Obs::new(state + action, [0, 1]);
    Ok(match action {
        6 => return Err("step"),
        0 => Step::terminal(obs, 7.),
        2 => Step {
            end: End::Truncated,
            ..Step::new(obs, 4.)
        },
        3 => Step {
            discount: 0.,
            ..Step::new(obs, 2.)
        },
        _ => Step::new(obs, 1.),
    })
}

#[test]
fn one_step_and_search_preserve_action_order_and_handle_live_cuts() {
    let mut model = Enumerated::new(step, Actor::default());
    model.gamma = 0.5;
    let root = Obs::new(1, [2, 0, 3, 1]);
    for lambda in [1., 0.25, 0.] {
        model.lambda = lambda;
        model.model.batches.clear();
        let values = OneStep::new(&mut model).values(&[&root]).unwrap();
        assert_eq!(values[0].values, [(2, 5.5), (0, 7.), (3, 2.), (1, 2.)]);
        assert_eq!(model.model.batches, [vec![1], vec![3, 2]]);
    }
    model.lambda = 1.;
    let uniform = Deterministic::new(0.5, step, |obs| f64::from(obs.state)).unwrap();
    let mut simple = Planner::new(uniform, 16);
    let mut guided = Planner::new(model, 16);
    simple.spec.noise = Noise::Zero;
    guided.spec.noise = Noise::Zero;
    let other = Obs::new(3, [0, 1]);
    let rows = [(3, &root), (45, &other)];
    assert_eq!(
        reanalyze(&mut guided.recurrent(), rows).unwrap(),
        reanalyze(&mut simple.recurrent(), rows).unwrap()
    );
}

#[test]
fn priors_are_per_legal_action_even_when_all_are_tiny() {
    let mut model = Enumerated::new(step, Actor::default());
    let obs = Obs::new(4, [1, 0]);
    model.model.weights = Some(vec![1e-250, 2e-250]);
    let mut batch = Vec::new();
    model.initial(&[&obs], &mut batch);
    let Node::Decision {
        priors, actions, ..
    } = &batch[0]
    else {
        panic!()
    };
    assert_eq!(actions, &[1, 0]);
    assert_eq!(priors, &[0.5, 1.]);
    for weights in [
        vec![0., 0.],
        vec![1., -1.],
        vec![f64::NAN, 1.],
        vec![1., f64::INFINITY],
    ] {
        model.model.weights = Some(weights);
        assert_eq!(
            OneStep::new(&mut model).values(&[&obs]),
            Err(PlanError::Model)
        );
        assert_eq!(model.last_error(), Some(&Error::InvalidWeight));
    }
    model.model.weights = Some(vec![1.]);
    assert_eq!(
        OneStep::new(&mut model).values(&[&obs]),
        Err(PlanError::Model)
    );
    assert_eq!(
        model.last_error(),
        Some(&Error::Search(sampled::Error::InconsistentInformation))
    );
}

#[test]
fn failed_batches_retain_the_specific_cause_until_the_next_inference() {
    let mut planner = Planner::new(Enumerated::new(step, Actor::default()), 16);
    let mut rng = Rng::new(14);
    for (obs, why) in [
        (Obs::new(9, [0, 1]), Error::Proposal("predict")),
        (Obs::new(1, [0, 6]), Error::Dynamics("step")),
        (Obs::new(8, [1, 0]), Error::Proposal("predict")),
    ] {
        assert_eq!(
            planner.recurrent().act(&obs, &mut rng),
            Err(PlanError::Model)
        );
        assert_eq!(planner.evaluator.last_error(), Some(&why));
    }
    let ok = Obs::new(1, [0, 1]);
    planner.evaluator.gamma = -0.5;
    assert_eq!(
        planner.recurrent().act(&ok, &mut rng),
        Err(PlanError::Model)
    );
    planner.evaluator.gamma = 0.5;
    planner.evaluator.lambda = f64::NAN;
    assert_eq!(
        planner.recurrent().act(&ok, &mut rng),
        Err(PlanError::Model)
    );
    planner.evaluator.lambda = 1.;
    assert!(planner.recurrent().act(&ok, &mut rng).is_ok());
    assert_eq!(planner.evaluator.last_error(), None);
}
