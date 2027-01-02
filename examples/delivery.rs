//! A courier can take a local job now or pay to load a more valuable shipment.
//! Run with `cargo run --locked --example delivery`.

use arbolearn::rl::{
    Discrete, Env, Policy, Runner, Step,
    planning::{Deterministic, PlanError, Planner},
};
use arbolearn::rng::Rng;
use arbolearn::search::Noise;

#[derive(Clone, Copy)]
enum Van {
    Ready,
    Loaded,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Job {
    Local,
    Load,
    Deliver,
}

type View = Discrete<Van, Job>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Both the simulator and the real environment use these rules. Trying an action during planning never changes the state of the real van.
fn predict(van: &Van, job: Job) -> std::result::Result<Step<View>, &'static str> {
    match (van, job) {
        (Van::Ready, Job::Local) => Ok(Step::terminal(View::new(Van::Done, []), 1.)),
        (Van::Ready, Job::Load) => Ok(Step::new(View::new(Van::Loaded, [Job::Deliver]), -1.)),
        (Van::Loaded, Job::Deliver) => Ok(Step::terminal(View::new(Van::Done, []), 4.)),
        _ => Err("job unavailable"),
    }
}

impl Env for Van {
    type Observation = View;
    type Action = Job;
    type Reward = f64;
    type Error = &'static str;

    fn reset(&mut self, _: &mut Rng) -> std::result::Result<View, Self::Error> {
        *self = Self::Ready;
        Ok(View::new(*self, [Job::Local, Job::Load]))
    }

    fn step(&mut self, job: &Job, _: &mut Rng) -> std::result::Result<Step<View>, Self::Error> {
        let next = predict(self, *job)?;
        *self = next.observation.state;
        Ok(next)
    }
}

fn drive(mut policy: impl Policy<View, Action = Job, Error = PlanError>) -> Result<f64> {
    let mut runner = Runner::new(Van::Ready, 7);
    let mut total = 0.;
    loop {
        let row = runner.step(&mut policy)?;
        total += row.next.reward;
        println!("{:?} paid {:+}, total {total}", row.action, row.next.reward);
        if row.next.end.done() {
            return Ok(total);
        }
    }
}

fn compare() -> Result<(f64, f64)> {
    // No discount and no estimate of unfinished work at a new leaf.
    let model = Deterministic::new(1., predict, |_| 0.)?;
    let mut planner = Planner::new(model, 16);
    planner.spec.noise = Noise::Zero;
    println!("One step");
    let immediate = drive(planner.one_step())?;
    println!("MCTS");
    let planned = drive(planner.recurrent())?;
    Ok((immediate, planned))
}

fn main() -> Result<()> {
    compare()?;
    Ok(())
}

#[test]
fn planning_recovers_the_cost_of_loading() -> Result<()> {
    assert_eq!(compare()?, (1., 3.));
    Ok(())
}
