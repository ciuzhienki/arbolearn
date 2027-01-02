//! An isolated cue, a configurable number of blank frames, and one choice.

use arbolearn::rl::{Env, Step};
use arbolearn::rng::Rng;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Screen {
    Flash(bool),
    Blank,
    Choose,
    Finished,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Action {
    Wait,
    Choose(bool),
}

pub struct Light {
    screen: Screen,
    right: bool,
    blanks: usize,
    remaining: usize,
}

impl Light {
    pub fn new(blanks: usize) -> Self {
        Self {
            screen: Screen::Finished,
            right: false,
            blanks,
            remaining: 0,
        }
    }
}

impl Env for Light {
    type Observation = Screen;
    type Action = Action;
    type Reward = f64;
    type Error = &'static str;

    fn reset(&mut self, rng: &mut Rng) -> std::result::Result<Screen, Self::Error> {
        self.right = rng.open01() < 0.5;
        self.remaining = self.blanks;
        self.screen = Screen::Flash(self.right);
        Ok(self.screen)
    }

    fn step(
        &mut self,
        action: &Action,
        _: &mut Rng,
    ) -> std::result::Result<Step<Screen>, Self::Error> {
        self.screen = match (self.screen, *action) {
            (Screen::Flash(_) | Screen::Blank, Action::Wait) => {
                if self.remaining == 0 {
                    Screen::Choose
                } else {
                    self.remaining -= 1;
                    Screen::Blank
                }
            }
            (Screen::Choose, Action::Choose(right)) => {
                self.screen = Screen::Finished;
                return Ok(Step::terminal(self.screen, f64::from(right == self.right)));
            }
            _ => return Err("action unavailable on this screen"),
        };
        Ok(Step::new(self.screen, 0.0))
    }
}
