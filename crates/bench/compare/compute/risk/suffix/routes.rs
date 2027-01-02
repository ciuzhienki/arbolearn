//! Keep complete first skills and replay their observed continuations once per state.

use crate::{Counts, Event, Step, Task};
use std::io::{self, Write};

#[derive(Default)]
pub struct Routes(Vec<Vec<Event>>);

impl Routes {
    pub fn record(&mut self, first: &[Event]) {
        assert!(!first.is_empty());
        let path = first.to_vec();
        for (index, &(s, a, step)) in path.iter().enumerate() {
            assert!(Task::Bridge.skill(s) && a == 1 && step.duration == 1);
            if index + 1 == path.len() {
                assert!(step.fell || !Task::Bridge.skill(step.dest));
            } else {
                assert!(!step.fell && step.dest == path[index + 1].0);
            }
        }
        self.0.push(path);
    }

    pub fn share(&self, model: &mut [Vec<Counts>]) {
        for path in &self.0 {
            let last = path.last().unwrap().2;
            let mut seen = [false; 18];
            seen[path[0].0] = true;
            for (i, &(s, _, _)) in path.iter().enumerate().skip(1) {
                if !std::mem::replace(&mut seen[s], true) {
                    model[s][Task::Bridge.primitives()].add(Step {
                        duration: path.len() - i,
                        ..last
                    });
                }
            }
        }
    }

    pub fn write(&self, out: &mut impl Write) -> io::Result<()> {
        out.write_all(b",")?;
        for path in &self.0 {
            for &(s, a, step) in path {
                let fields = [s, a, step.dest, usize::from(step.fell)];
                out.write_all(&fields.map(|v| char::from_digit(v as u32, 36).unwrap() as u8))?;
            }
            out.write_all(b"/")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evidence::empty;

    fn event(state: usize, next: usize) -> Event {
        (
            state,
            1,
            Step {
                dest: next,
                duration: 1,
                fell: next == 0,
            },
        )
    }

    #[test]
    fn both_outcomes_count_without_creating_extra_primitive_steps() {
        let mut routes = Routes::default();
        routes.record(&[event(14, 15), event(15, 0)]);
        routes.record(&[event(14, 15), event(15, 16), event(16, 17), event(17, 18)]);
        let mut model: Vec<_> = (0..18).map(|s| empty(Task::Bridge, s)).collect();
        routes.share(&mut model);
        assert_eq!(model[14][3].n, 0);
        assert_eq!(
            (model[15][3].n, model[15][3].hits, model[15][3].calls),
            (2, 1, 4)
        );
        assert_eq!(model[16][3].n, 1);
        assert_eq!(model[17][3].calls, 1);
        assert!(model.iter().all(|row| row[..3].iter().all(|c| c.n == 0)));
    }

    #[test]
    #[should_panic]
    fn reject_a_fragment() {
        Routes::default().record(&[event(0, 1)]);
    }

    #[test]
    #[should_panic]
    fn reject_crossing_a_reset() {
        Routes::default().record(&[event(15, 0), event(0, 1)]);
    }
}
