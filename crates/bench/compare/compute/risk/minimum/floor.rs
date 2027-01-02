//! Reserve an initial quarter of primitive calls for complete skill probes.

use crate::search::{Evidence, Mode, Root};
use crate::task::{DEPTH, Step};

pub const MODES: [(&str, Mode); 8] = [
    ("0", Mode::Fixed(0)),
    ("25", Mode::Fixed(1)),
    ("50", Mode::Fixed(2)),
    ("75", Mode::Fixed(3)),
    ("max", Mode::Fixed(4)),
    ("u", Mode::Uncertain),
    ("p", Mode::Prefix(false)),
    ("g", Mode::Prefix(true)),
];

pub fn requested(root: &Root<'_>, calls: usize, remaining: usize) -> Option<usize> {
    if root.task.skill(root.state) && calls < root.cap / 4 {
        let skill = root.task.primitives();
        assert!(remaining >= root.task.duration(root.state, skill) + DEPTH);
        Some(skill)
    } else {
        None
    }
}

// One base-36 digit per complete prefix probe encodes its duration and fall indicator.
pub fn trace(root: &Root<'_>, mode: Mode, evidence: &Evidence) -> String {
    let mut text = String::new();
    if !matches!(mode, Mode::Prefix(_)) || !root.task.skill(root.state) {
        return text;
    }
    let mut used = 0;
    for &(action, step, end, probe) in &evidence.samples {
        if used >= root.cap / 4 {
            assert!(!probe);
            return text;
        }
        assert!(probe && action == root.task.primitives());
        assert!(step.fell || !root.task.skill(step.dest));
        used += step.duration;
        assert_eq!(end, used);
        let digit = step.duration - 1 + 18 * usize::from(step.fell);
        text.push(char::from_digit(digit as u32, 36).unwrap());
    }
    panic!("protected prefix was not followed by a simulation");
}

// Four digits preserve the allocation, direct observation, simulation duration, and fall count.
pub fn ordered(text: &mut String, row: &Evidence, events: &[(usize, usize, Step)]) {
    text.push('|');
    let mut start = 0;
    for &(a, step, end, probe) in &row.samples {
        let falls = events[start..end].iter().filter(|x| x.2.fell).count();
        let fields = [
            a + 5 * usize::from(probe),
            step.duration - 1 + 18 * usize::from(step.fell),
            end - start,
            falls,
        ];
        for digit in fields {
            text.push(char::from_digit(digit as u32, 36).unwrap());
        }
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::task::{Law, Task};

    #[test]
    fn finish_the_crossing_probe_and_match_both_prefixes() {
        for (level, expected) in [(0., "hh"), (1., "xx")] {
            let law = Law {
                task: Task::Bridge,
                level,
            };
            let root = Root {
                task: law.task,
                state: 0,
                sample: &|s, a, rng| law.sample(s, a, rng),
                seed: 13,
                cap: 96,
            };
            for mode in [Mode::Prefix(true), Mode::Prefix(false)] {
                let row = root.run(mode);
                assert_eq!(trace(&root, mode, &row), expected);
                assert_eq!(row.ledger.used(), 96);
            }
        }
    }

    #[test]
    fn a_root_without_a_skill_is_unchanged() {
        let law = Law {
            task: Task::Cliff,
            level: 0.5,
        };
        let root = Root {
            task: law.task,
            state: 36,
            sample: &|s, a, rng| law.sample(s, a, rng),
            seed: 19,
            cap: 768,
        };
        for (flag, original) in [(false, Mode::Fixed(0)), (true, Mode::Uncertain)] {
            let row = root.run(Mode::Prefix(flag));
            assert_eq!(row.samples, root.run(original).samples);
        }
    }
}
