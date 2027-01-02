//! Transfer one frozen corridor skill to a light that changes after every physical step.

use super::{Map, RangeInclusive, Result, Skills, Study, View, report, review};
use arbolearn::{
    rl::{Env, Step},
    rng::Rng,
};

const WIDTH: usize = 9;

#[derive(Clone)]
struct Crossing {
    gate: usize,
    fatal: bool,
    column: Option<usize>,
    red: bool,
}

impl Crossing {
    fn new(gate: usize, fatal: bool) -> Self {
        Self {
            gate,
            fatal,
            column: None,
            red: false,
        }
    }
}

impl Env for Crossing {
    type Action = usize;
    type Reward = f64;
    type Observation = View;
    type Error = &'static str;

    fn reset(&mut self, _: &mut Rng) -> std::result::Result<View, Self::Error> {
        self.column = Some(0);
        self.red = false;
        Ok(View::new(0, [0, 2]))
    }

    fn step(
        &mut self,
        &action: &usize,
        rng: &mut Rng,
    ) -> std::result::Result<Step<View>, Self::Error> {
        let mut column = self.column.ok_or("reset required")?;
        let advance = match action {
            0 => false,
            2 => true,
            _ => return Err("expected wait or advance"),
        };
        let blocked = advance && self.red && column + 1 == self.gate;
        column += usize::from(advance && !blocked);
        let goal = column == WIDTH - 1;
        let done = goal || (blocked && self.fatal);
        // The current color decides this crossing. Use one common word per step even on failure or arrival.
        self.red ^= rng.next_u64() >> 62 == 0;
        self.column = (!done).then_some(column);
        let state = column + WIDTH * usize::from(self.red);
        Ok(if done {
            Step::terminal(View::new(state, []), f64::from(goal))
        } else {
            Step::new(View::new(state, [0, 2]), 0.)
        })
    }
}

fn panel(blocks: RangeInclusive<u64>, review: bool) -> Result<()> {
    let study = Study {
        source: crate::discover()?.0,
        empty: Skills::discover(&[], [])?,
        blocks,
        review,
    };
    if review {
        review::header();
    } else {
        report::header();
    }
    for gate in 2..WIDTH {
        for (name, fatal) in [("stop", false), ("fail", true)] {
            study.task(
                &format!("{name}-{gate}"),
                &Crossing::new(gate, fatal),
                Map::Lake(WIDTH),
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "first crossing panel with both views"]
fn views_first() -> Result<()> {
    panel(2201..=2216, false)
}

#[test]
#[ignore = "repeat with both views on fresh blocks"]
fn views_second() -> Result<()> {
    panel(2301..=2316, false)
}

#[test]
#[ignore = "first crossing panel with review"]
fn review_first() -> Result<()> {
    panel(2201..=2216, true)
}

#[test]
#[ignore = "repeat with review on fresh blocks"]
fn review_second() -> Result<()> {
    panel(2301..=2316, true)
}

#[test]
fn current_color_decides_the_crossing_before_the_shared_flip() -> Result<()> {
    for seed in 0..32 {
        let mut expected = Rng::new(seed);
        let changes = expected.next_u64() >> 62 == 0;
        for fatal in [false, true] {
            for red in [false, true] {
                for action in [0, 2] {
                    let mut task = Crossing::new(8, fatal);
                    let mut rng = Rng::new(seed);
                    assert_eq!(task.reset(&mut rng)?, View::new(0, [0, 2]));
                    task.column = Some(7);
                    task.red = red;
                    let step = task.step(&action, &mut rng)?;
                    assert_eq!(rng, expected);
                    assert_eq!(step.end.done(), action == 2 && (fatal || !red));
                    assert_eq!(step.reward, f64::from(action == 2 && !red));
                    assert_eq!(step.observation.state / WIDTH, usize::from(red ^ changes));
                    assert_eq!(
                        step.observation.state % WIDTH,
                        if step.reward == 1. { 8 } else { 7 }
                    );
                    if step.end.done() {
                        assert!(task.step(&0, &mut rng).is_err());
                    }
                }
            }
        }
    }
    Ok(())
}
