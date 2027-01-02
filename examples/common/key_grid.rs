//! Rules, training, and evaluation shared by the command line and the browser experiment.

use arbolearn::rl::control::{EpsilonGreedy, QTable};
use arbolearn::rl::{Discrete, Env, Report, Runner, Step, evaluate};
use arbolearn::rng::Rng;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, Default, Hash, Eq, PartialEq)]
pub struct Position {
    pub x: i8,
    pub y: i8,
    pub key: bool,
}

#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub struct Move(pub i8, pub i8);

pub type View = Discrete<Position, Move>;
pub type Table = QTable<Position, Move>;
pub const LIMIT: usize = 40;
pub const GAMMA: f64 = 0.95;
pub const EVALUATION_SEED: u64 = 817;

impl Position {
    fn destination(self, Move(dx, dy): Move) -> Option<Self> {
        let (x, y) = (self.x + dx, self.y + dy);
        if dx.abs() + dy.abs() != 1 || !(0..5).contains(&x) || !(0..4).contains(&y) {
            return None;
        }
        if x == 2 && (y != 2 || !self.key) {
            return None;
        }
        Some(Self {
            x,
            y,
            key: self.key || (x, y) == (0, 3),
        })
    }

    /// Simulate a legal move without touching the live episode.
    pub fn simulate(&self, action: Move) -> Result<Step<View>, &'static str> {
        let next = self.destination(action).ok_or("blocked move")?;
        Ok(if (next.x, next.y) == (4, 0) {
            Step::terminal(Discrete::new(next, []), 9.0)
        } else {
            Step::new(next.view(), -1.0)
        })
    }

    pub fn view(self) -> View {
        let actions = [Move(1, 0), Move(-1, 0), Move(0, -1), Move(0, 1)]
            .into_iter()
            .filter(|&m| self.destination(m).is_some())
            .collect::<Vec<_>>();
        Discrete::new(self, actions)
    }
}

impl Env for Position {
    type Observation = View;
    type Action = Move;
    type Reward = f64;
    type Error = &'static str;

    fn reset(&mut self, _: &mut Rng) -> Result<View, Self::Error> {
        *self = Self::default();
        Ok(self.view())
    }

    fn step(&mut self, action: &Move, _: &mut Rng) -> Result<Step<View>, Self::Error> {
        let step = self.simulate(*action)?;
        *self = step.observation.state;
        Ok(step)
    }
}

pub fn train(
    seed: u64,
    on_policy: bool,
    steps: usize,
    epsilon: f64,
) -> Result<Table, Box<dyn std::error::Error>> {
    let limit = NonZeroUsize::new(LIMIT).ok_or("zero limit")?;
    let mut runner = Runner::new(Position::default(), seed).with_time_limit(limit);
    let mut table = Table::default();
    let behavior = EpsilonGreedy::new(epsilon)?;
    for _ in 0..steps {
        let row = runner.step(&mut table.policy(behavior))?;
        if on_policy {
            table.expected_sarsa(&row, 0.2, GAMMA, behavior)?;
        } else {
            table.q_learning(&row, 0.2, GAMMA)?;
        }
    }
    Ok(table)
}

pub fn score(table: &Table) -> Result<Report, Box<dyn std::error::Error>> {
    let mut greedy = table.policy(EpsilonGreedy::GREEDY);
    Ok(evaluate(
        Position::default(),
        &mut greedy,
        EVALUATION_SEED,
        100,
        LIMIT,
    )?)
}
