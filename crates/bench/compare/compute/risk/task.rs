//! The planner can request steps, inspect the menu, and run a skill to release.

use arbolearn::rng::Rng;

pub const HORIZON: usize = 64;
pub const DEPTH: usize = 24;
pub const PENALTY: f64 = 99.;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Task {
    Cliff,
    Bridge,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Step {
    pub dest: usize,
    pub fell: bool,
    pub duration: usize,
}

impl Step {
    pub fn reward(self) -> f64 {
        -(self.duration as f64) - PENALTY * f64::from(self.fell)
    }
}

pub type Sample<'a> = dyn Fn(usize, usize, &mut Rng) -> Step + 'a;

impl Task {
    pub fn live(self) -> usize {
        match self {
            Self::Cliff => 37,
            Self::Bridge => 18,
        }
    }

    pub fn reset(self) -> usize {
        match self {
            Self::Cliff => 36,
            Self::Bridge => 0,
        }
    }

    pub fn primitives(self) -> usize {
        match self {
            Self::Cliff => 4,
            Self::Bridge => 3,
        }
    }

    pub fn skill(self, s: usize) -> bool {
        match self {
            Self::Cliff => (24..35).contains(&s),
            Self::Bridge => s < self.live(),
        }
    }

    pub fn count(self, s: usize) -> usize {
        self.primitives() + usize::from(self.skill(s))
    }

    pub fn duration(self, s: usize, a: usize) -> usize {
        if a != self.primitives() {
            return 1;
        }
        match self {
            Self::Cliff => 35 - s,
            Self::Bridge => self.live() - s,
        }
    }

    pub fn execute(
        self,
        s: usize,
        a: usize,
        room: usize,
        sample: &Sample<'_>,
        rng: &mut Rng,
    ) -> Step {
        assert!(room > 0 && a < self.count(s));
        if a < self.primitives() {
            return sample(s, a, rng);
        }
        let mut at = s;
        for duration in 1..=room {
            let step = sample(at, 1, rng);
            if step.fell || !self.skill(step.dest) || duration == room {
                return Step { duration, ..step };
            }
            at = step.dest;
        }
        unreachable!()
    }
}

// The generator and offline evaluator share one transition kernel. An independent verifier propagates mass using its own dynamics.
pub struct Law {
    pub task: Task,
    pub level: f64,
}

impl Law {
    pub fn draw(band: usize, rng: &mut Rng) -> Self {
        let (task, lo, hi) = match band {
            0 => (Task::Cliff, 0.80, 0.88),
            1 => (Task::Cliff, 0.35, 0.74),
            2 => (Task::Bridge, 0.002, 0.02),
            3 => (Task::Bridge, 0.12, 0.45),
            _ => unreachable!(),
        };
        Self {
            task,
            level: lo + (hi - lo) * rng.open01(),
        }
    }

    pub fn edges(&self, s: usize, a: usize) -> [(Step, f64); 3] {
        let edge = |dest, fell| Step {
            dest,
            fell,
            duration: 1,
        };
        match self.task {
            Task::Cliff => {
                let slip = (1. - self.level) / 2.;
                [(a, self.level), ((a + 1) % 4, slip), ((a + 3) % 4, slip)].map(|(direction, p)| {
                    let (x, y) = (s % 12, s / 12);
                    let dest = match direction {
                        0 => 12 * y.saturating_sub(1) + x,
                        1 => 12 * y + (x + 1).min(11),
                        2 => 12 * (y + 1).min(3) + x,
                        _ => 12 * y + x.saturating_sub(1),
                    };
                    let (next, fell) = match dest {
                        37..47 => (36, true),
                        47 => (37, false),
                        _ => (dest, false),
                    };
                    (edge(next, fell), p)
                })
            }
            Task::Bridge => {
                let risk = if a == 1 && s >= 15 { self.level } else { 0. };
                let stay = match a {
                    0 => 2. / 3.,
                    1 => 0.,
                    2 => 1.,
                    _ => unreachable!(),
                };
                [
                    (edge(0, true), risk),
                    (edge(s, false), stay),
                    (edge(s + 1, false), 1. - risk - stay),
                ]
            }
        }
    }

    pub fn sample(&self, s: usize, a: usize, rng: &mut Rng) -> Step {
        let mut r = rng.open01();
        for (step, p) in self.edges(s, a) {
            if r < p {
                return step;
            }
            r -= p;
        }
        unreachable!()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_entire_bridge_skill_must_be_metered() {
        for (p, dest, duration) in [(1., 0, 16), (0., 18, 18)] {
            let law = Law {
                task: Task::Bridge,
                level: p,
            };
            let step = Task::Bridge.execute(
                0,
                3,
                DEPTH,
                &|s, a, r| law.sample(s, a, r),
                &mut Rng::new(1),
            );
            assert_eq!(
                (step.dest, step.duration, step.fell),
                (dest, duration, p == 1.)
            );
        }
    }
}
