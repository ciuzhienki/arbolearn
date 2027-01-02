//! Fit source commands from public demonstrations and learn from the player's own outcomes.

use arbolearn::rl::options::{Demonstration, Skills};
use std::array;

type Demo = Demonstration<usize>;
type Routes = [usize; 8];

pub fn code(path: &Demo) -> usize {
    path.steps.iter().fold(0, |plan, &(_, a)| 2 * plan + a)
}

#[derive(Clone, Copy)]
pub struct Library {
    pub full: u8,
    pub first: u8,
    pub positive: u8,
}

fn fit(paths: &[Demo]) -> [u8; 2] {
    let mut slots = [0; 2];
    let skills = Skills::discover(paths, 2..4).expect("valid source paths");
    for (slot, skill) in slots.iter_mut().zip(skills.entries()) {
        if let Some(path) = paths.iter().find(|path| {
            path.gain > 0.
                && skill.starts.contains(&path.steps[0].0)
                && skill.goals.contains(&path.end)
                && path
                    .steps
                    .iter()
                    .all(|(s, a)| skill.policy.get(s) == Some(a))
        }) {
            *slot = 1 << code(path);
        }
    }
    slots
}

pub fn discover(paths: &[Demo]) -> Library {
    let [first, second] = fit(paths);
    let successes = paths
        .iter()
        .filter(|path| path.gain > 0.)
        .cloned()
        .collect::<Vec<_>>();
    let [left, right] = fit(&successes);
    Library {
        full: first | second,
        first,
        positive: left | right,
    }
}

// At each fork put the smaller child signature first. A tie leaves the action correspondence unidentified.
fn canonical(terminals: Routes) -> Option<(Routes, Routes)> {
    let mut order: Routes = array::from_fn(|i| i);
    let mut degrees = terminals.map(|label| terminals.iter().filter(|&&x| x == label).count());
    for width in [1, 2, 4] {
        for (nodes, labels) in order
            .chunks_exact_mut(2 * width)
            .zip(degrees.chunks_exact_mut(2 * width))
        {
            let (left, right) = labels.split_at(width);
            if left == right {
                return None;
            }
            if left > right {
                nodes.rotate_left(width);
                labels.rotate_left(width);
            }
        }
    }
    Some((degrees, order))
}

pub fn match_routes(source: Routes, target: Routes) -> Option<Routes> {
    let (a, from) = canonical(source)?;
    let (b, to) = canonical(target)?;
    if a != b {
        return None;
    }
    let mut mapping = [0; 8];
    for (s, t) in from.into_iter().zip(to) {
        mapping[s] = t;
    }
    Some(mapping)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Menu {
    prior: [f64; 8],
    groups: Routes,
    ties: u8,
}

impl Default for Menu {
    fn default() -> Self {
        Self {
            prior: [0.5; 8],
            groups: array::from_fn(|i| i),
            ties: 0,
        }
    }
}

pub fn menus(paths: &[Demo], library: Library, target: Routes, map: Option<Routes>) -> [Menu; 8] {
    let mut choices = [Menu::default(); 8];
    choices[1].groups = target.map(|node| {
        target
            .iter()
            .position(|&x| x == node)
            .expect("own terminal")
    });
    for (i, value) in choices[2].prior.iter_mut().enumerate() {
        if library.full & (1 << i) != 0 {
            *value = 1.
        }
    }
    if let Some(mapping) = map {
        for (s, t) in mapping.into_iter().enumerate() {
            for (index, slots) in [(3, library.first), (4, library.positive), (7, library.full)] {
                if slots & (1 << s) != 0 {
                    choices[index].prior[t] = 1.
                }
            }
            if library.full & (1 << s) != 0 {
                choices[6].ties |= 1 << t;
            }
            let mut hits = 1.;
            let mut total = 2.;
            for episode in paths.iter().filter(|p| code(p) == s) {
                hits += f64::from(episode.gain > 0.);
                total += 1.;
            }
            choices[5].prior[t] = hits / total;
        }
    }
    choices
}

const WINDOWS: [usize; 3] = [1, 4, 48];

pub struct Forecast {
    observations: usize,
    history: u64,
    weights: [f64; 3],
    predictions: Option<[f64; 3]>,
}

impl Default for Forecast {
    fn default() -> Self {
        Self {
            observations: 0,
            history: 0,
            weights: [1.; 3],
            predictions: None,
        }
    }
}

impl Forecast {
    fn fixed(&self, window: usize) -> f64 {
        let n = self.observations.min(window);
        let matches = (self.history & ((1 << n) - 1)).count_ones();
        (1. + f64::from(matches)) / (n + 2) as f64
    }

    pub fn predict(&mut self, window: usize) -> f64 {
        if window != 0 {
            return self.fixed(window);
        }
        let predictions = WINDOWS.map(|w| self.fixed(w));
        self.predictions = Some(predictions);
        let sum = predictions
            .into_iter()
            .zip(self.weights)
            .map(|(p, w)| p * w)
            .sum::<f64>();
        sum / self.weights.iter().sum::<f64>()
    }

    pub fn observe(&mut self, correct: bool) {
        if let Some(predictions) = self.predictions.take() {
            for (weight, p) in self.weights.iter_mut().zip(predictions) {
                *weight *= if correct { p } else { 1. - p };
            }
        }
        self.observations += 1;
        self.history = (self.history << 1) | u64::from(correct);
    }
}

#[derive(Default)]
pub struct Player {
    pub forecast: Forecast,
    menu: Menu,
    attempts: [u32; 8],
    deliveries: [u32; 8],
}

impl Player {
    pub fn new(menu: Menu) -> Self {
        Self {
            menu,
            ..Self::default()
        }
    }

    pub fn choose(&mut self, cue: usize, window: usize, bonus: f64) -> usize {
        let accuracy = self.forecast.predict(window);
        let mut best = 0;
        let mut peak = f64::NEG_INFINITY;
        for i in 0..8 {
            let group = self.menu.groups[i];
            let n = f64::from(self.attempts[group]);
            let rate = (2. * self.menu.prior[i] + f64::from(self.deliveries[group])) / (n + 2.);
            let guard = if i / 4 == cue {
                accuracy
            } else {
                1. - accuracy
            };
            let score = (rate + bonus / (n + 1.).sqrt()) * (4. - 3. * guard);
            let preferred = |route| self.menu.ties & (1u8 << route) != 0;
            if score > peak || (score == peak && preferred(i) && !preferred(best)) {
                best = i;
                peak = score;
            }
        }
        best
    }

    pub fn update(&mut self, cue: usize, plan: usize, reward: i32) {
        let group = self.menu.groups[plan];
        self.attempts[group] += 1;
        if reward != -2 {
            self.deliveries[group] += 1;
            self.forecast.observe((plan / 4 == cue) == (reward == -1));
        }
    }
}
