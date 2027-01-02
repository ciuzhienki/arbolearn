//! The standard lake and cliff tasks. Boundary actions are legal and keep the agent in place.

use crate::{Error, Space, Spec, Task, discrete_step, view};
use arbolearn::rl::{
    Discrete, Env, Step,
    mdp::{self, Branch, Mdp},
};
use arbolearn::rng::Rng;

fn slide(action: usize, success: f64, rng: &mut Rng) -> Result<usize, Error> {
    if action >= 4 {
        return Err(Error::InvalidAction);
    }
    if success == 1.0 {
        return Ok(action);
    }
    let outcomes = directions(action, success);
    let index = rng
        .weighted_index(outcomes.iter().map(|&(p, _)| p))
        .ok_or(Error::InvalidProbability)?;
    Ok(outcomes.get(index).ok_or(Error::InvalidAction)?.1)
}

fn directions(action: usize, success: f64) -> [(f64, usize); 3] {
    let side = (1.0 - success) * 0.5;
    [
        (side, (action + 3) % 4),
        (success, action),
        (side, (action + 1) % 4),
    ]
}

fn distribution(
    action: usize,
    success: f64,
    transition: impl Fn(usize) -> (usize, f64),
) -> Vec<Branch> {
    directions(action, success)
        .into_iter()
        .filter(|&(p, _)| p > 0.0)
        .map(|(p, direction)| {
            let (next, reward) = transition(direction);
            Branch::new(p, next, reward)
        })
        .collect()
}

fn destination(index: usize, direction: usize, cols: usize, len: usize) -> usize {
    match direction {
        0 if !index.is_multiple_of(cols) => index - 1,
        1 if index < len - cols => index + cols,
        2 if !(index + 1).is_multiple_of(cols) => index + 1,
        3 if index >= cols => index - cols,
        _ => index,
    }
}

/// Cross a frozen lake. Actions 0 to 3 move left, down, right, and up. With the default ice, the requested direction and the two perpendicular directions are equally likely.
#[derive(Clone, Debug)]
pub struct FrozenLake {
    id: &'static str,
    map: Vec<u8>,
    cols: usize,
    start: usize,
    current: Option<usize>,
    success: f64,
    limit: usize,
}

impl Default for FrozenLake {
    fn default() -> Self {
        Self {
            id: "FrozenLake-v1",
            map: b"SFFFFHFHFFFHHFFG".to_vec(),
            cols: 4,
            start: 0,
            current: None,
            success: 1.0 / 3.0,
            limit: 100,
        }
    }
}

impl FrozenLake {
    /// Enumerate the exact lake model. Terminals have no outgoing actions.
    /// Apply any episode time limit separately to a runner.
    pub fn model(&self) -> Result<Mdp, mdp::Error> {
        let states = self
            .map
            .iter()
            .enumerate()
            .map(|(current, &tile)| {
                if matches!(tile, b'G' | b'H') {
                    return vec![Vec::new(); 4];
                }
                (0..4)
                    .map(|action| {
                        distribution(action, self.success, |direction| {
                            let next = destination(current, direction, self.cols, self.map.len());
                            (next, f64::from(self.map.get(next) == Some(&b'G')))
                        })
                    })
                    .collect()
            })
            .collect();
        Mdp::new(self.start, states)
    }

    /// The four by four task without slipping.
    pub fn dry() -> Self {
        Self {
            success: 1.0,
            ..Self::default()
        }
    }

    /// The larger standard board.
    pub fn large() -> Self {
        Self {
            id: "FrozenLake8x8-v1",
            cols: 8,
            limit: 200,
            map: concat!(
                "SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF", "FFFHFFFF", "FHHFFFHF", "FHFFHFHF",
                "FFFHFFFG"
            )
            .as_bytes()
            .to_vec(),
            ..Self::default()
        }
    }

    /// One S, at least one G, and any number of F or H squares. [`Task::runner`] applies the declared step limit. Zero disables it. Direct calls to [`Env::step`] have no time limit.
    pub fn new(rows: &[&str], success: f64, limit: usize) -> Result<Self, Error> {
        if !(0.0..=1.0).contains(&success) {
            return Err(Error::InvalidProbability);
        }
        let cols = rows.first().ok_or(Error::InvalidMap)?.len();
        if cols == 0 || rows.iter().any(|r| r.len() != cols) {
            return Err(Error::InvalidMap);
        }
        let map = rows.concat().into_bytes();
        let mut starts = map
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| (b == b'S').then_some(i));
        let start = starts.next().ok_or(Error::InvalidMap)?;
        if starts.next().is_some()
            || !map.contains(&b'G')
            || map.iter().any(|c| !b"SFHG".contains(c))
        {
            return Err(Error::InvalidMap);
        }
        Ok(Self {
            id: "CustomLake",
            map,
            cols,
            start,
            current: None,
            success,
            limit,
        })
    }
}

impl Task for FrozenLake {
    fn spec(&self) -> Spec {
        Spec::new(
            self.id,
            Space::Discrete(self.map.len()),
            Space::Discrete(4),
            self.limit,
        )
    }
}

impl Env for FrozenLake {
    type Observation = Discrete<usize, usize>;
    type Action = usize;
    type Reward = f64;
    type Error = Error;

    fn reset(&mut self, _: &mut Rng) -> Result<Self::Observation, Error> {
        self.current = Some(self.start);
        Ok(view(self.start, 4))
    }

    fn step(&mut self, &action: &usize, rng: &mut Rng) -> Result<Step<Self::Observation>, Error> {
        let current = self.current.ok_or(Error::NeedsReset)?;
        let next = destination(
            current,
            slide(action, self.success, rng)?,
            self.cols,
            self.map.len(),
        );
        let tile = *self.map.get(next).ok_or(Error::InvalidMap)?;
        let done = matches!(tile, b'G' | b'H');
        self.current = (!done).then_some(next);
        Ok(discrete_step(next, 4, f64::from(tile == b'G'), done))
    }
}

/// Walk along a cliff. Actions 0 to 3 move up, right, down, and left. A fall costs 100 and returns to the start within the same episode. The standard task has no time limit.
#[derive(Clone, Debug, Default)]
pub struct CliffWalking {
    current: Option<usize>,
    slippery: bool,
}

impl CliffWalking {
    fn success(&self) -> f64 {
        if self.slippery { 1.0 / 3.0 } else { 1.0 }
    }

    fn transition(current: usize, direction: usize) -> (usize, f64) {
        let next = destination(current, 3 - direction, 12, 48);
        if (37..47).contains(&next) {
            (36, -100.0)
        } else {
            (next, -1.0)
        }
    }

    /// Enumerate the exact cliff model. A fall moves to state 36 and leaves the episode running. The cliff tiles themselves are never observed.
    pub fn model(&self) -> Result<Mdp, mdp::Error> {
        let states = (0..48)
            .map(|current| {
                if current > 36 {
                    return vec![Vec::new(); 4];
                }
                (0..4)
                    .map(|action| {
                        distribution(action, self.success(), |direction| {
                            Self::transition(current, direction)
                        })
                    })
                    .collect()
            })
            .collect();
        Mdp::new(36, states)
    }

    pub fn slippery() -> Self {
        Self {
            slippery: true,
            ..Self::default()
        }
    }
}

impl Task for CliffWalking {
    fn spec(&self) -> Spec {
        Spec::new(
            "CliffWalking-v1",
            Space::Discrete(48),
            Space::Discrete(4),
            0,
        )
    }
}

impl Env for CliffWalking {
    type Observation = Discrete<usize, usize>;
    type Action = usize;
    type Reward = f64;
    type Error = Error;
    fn reset(&mut self, _: &mut Rng) -> Result<Self::Observation, Error> {
        self.current = Some(36);
        Ok(view(36, 4))
    }
    fn step(&mut self, &action: &usize, rng: &mut Rng) -> Result<Step<Self::Observation>, Error> {
        let current = self.current.ok_or(Error::NeedsReset)?;
        let direction = slide(action, self.success(), rng)?;
        let (next, reward) = Self::transition(current, direction);
        let done = next == 47;
        self.current = (!done).then_some(next);
        Ok(discrete_step(next, 4, reward, done))
    }
}

#[cfg(test)]
#[test]
fn simulator_and_model_agree_even_inside_a_sub_midpoint_interval() {
    // A uniform fraction starting at 1/2 hits the tiny middle interval. The two side probabilities both round to 1/2.
    for success in [0., 2f64.powi(-55), 1. / 3., 1.] {
        let mut lake = FrozenLake::new(&["FFF", "FSF", "FFG"], success, 10).unwrap();
        let mut table = lake.model().unwrap();
        for word in [0u64, 1 << 63, u64::MAX] {
            let mut direct = Rng::from_state([0, 1, 0, word.rotate_right(23)]).unwrap();
            let mut search = direct.clone();
            assert_eq!(
                lake.reset(&mut direct).unwrap(),
                table.reset(&mut search).unwrap()
            );
            let step = lake.step(&2, &mut direct).unwrap();
            assert_eq!(step, table.step(&2, &mut search).unwrap());
            assert_eq!(direct, search);
            if word == 1 << 63 && success == 2f64.powi(-55) {
                assert_eq!(step.observation.state, 5);
            }
        }
    }
}
