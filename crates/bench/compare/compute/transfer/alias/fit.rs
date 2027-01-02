//! Extract full routes and witnessed prefixes for skills that start at a junction.

use arbolearn::rl::options::{Demonstration, Skills};
use std::io::{self, BufRead, Write};

fn fit(endpoints: &str, words: &str) -> (u8, u8) {
    let traces: Vec<_> = words
        .chars()
        .map(|c| {
            let trial = c.to_digit(16).expect("three actions and a hit flag") as usize;
            let mut key = 1;
            let steps = (0..3)
                .rev()
                .map(|bit| {
                    let action = (trial >> bit) & 1;
                    let pair = (key, action);
                    key = 2 * key + action;
                    pair
                })
                .collect();
            Demonstration {
                steps,
                end: 8 + usize::from(endpoints.as_bytes()[trial % 8] - b'0'),
                gain: if trial >= 8 { 1. } else { -1. },
            }
        })
        .collect();
    let skills = Skills::discover(&traces, 2..4).expect("disjoint slots");
    let (mut whole, mut lifted) = (0, 0);
    for skill in skills.entries() {
        for trace in &traces {
            if trace.gain <= 0. || !skill.goals.contains(&trace.end) {
                continue;
            }
            let mut route = 0;
            for &(_, action) in &trace.steps {
                route = 2 * route + action;
            }
            for start in 0..=1 {
                if skill.starts.contains(&trace.steps[start].0)
                    && trace.steps[start..]
                        .iter()
                        .all(|(state, action)| skill.policy.get(state) == Some(action))
                {
                    lifted |= 1 << route;
                    if start == 0 {
                        whole |= 1 << route;
                    }
                }
            }
        }
    }
    (whole, lifted)
}

fn main() -> io::Result<()> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let row = line?;
        let (endpoints, words) = row.split_once(' ').expect("trace fields");
        let (whole, lifted) = fit(endpoints, words);
        writeln!(output, "{whole:02x}{lifted:02x}")?;
    }
    output.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_reachable_suffixes_after_a_shared_first_step() {
        // Local numbering puts the three unique terminals at 0, 4, and 7.
        let graph = "01123124";
        assert_eq!(fit(graph, "88cc"), (17, 17));
        assert_eq!(fit(graph, "ccff"), (0, 144));
        assert_eq!(fit(graph, "ccf"), (0, 16));
        assert_eq!(fit(graph, "ccf44"), (0, 0));
        assert_eq!(fit(graph, "cc"), (16, 16));
        assert_eq!(fit(graph, "8c"), (0, 0));
    }
}
