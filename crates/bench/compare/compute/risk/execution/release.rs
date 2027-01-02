//! Decide whether to stop after the first step using the paid stream only.

use super::Hist;
use std::sync::OnceLock;

const GUARD: [&str; 7] = ["G0", "G1", "G2", "G3", "G4", "G5", "G6"];
const LENGTH: [&str; 7] = ["L0", "L1", "L2", "L3", "L4", "L5", "L6"];

fn interrupt(index: usize, failures: usize, count: usize) -> bool {
    index == 0 || (index != 6 && (count == 0 || failures * (1 << (6 - index)) > count))
}

pub fn add(policies: &mut Vec<(&'static str, Vec<usize>)>, hist: &Hist, blind: bool, cap: usize) {
    static CHOICES: OnceLock<[usize; 4]> = OnceLock::new();
    let selected = if blind {
        CHOICES.get_or_init(|| {
            std::env::var("BRIDGE_CHOICES")
                .unwrap()
                .split(',')
                .map(|s| s.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap()
        })
    } else {
        &[7; 4]
    };
    let mut total = 0;
    let mut lost = 0;
    for row in hist {
        for (step, n) in &row[3] {
            total += n;
            lost += n * usize::from(step.fell);
        }
    }
    assert_eq!(policies[2].0, "Suffix");
    for (kind, menu) in [GUARD, LENGTH].into_iter().enumerate() {
        let picked = selected[2 * (cap / 96 - 1) + kind];
        assert!(!blind || picked < 7);
        for (index, label) in menu.into_iter().enumerate() {
            if blind && index != picked {
                continue;
            }
            let mut table = policies[2].1.clone();
            for (s, a) in table.iter_mut().enumerate() {
                let stop = if kind == 0 {
                    interrupt(index, lost, total)
                } else {
                    18 - s > index * 3
                };
                if *a == 3 && stop {
                    *a = 1;
                }
            }
            policies.push((label, table));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_cutoff_stays_in_the_skill() {
        assert!(interrupt(0, 0, 10));
        assert!(!interrupt(1, 1, 32));
        assert!(interrupt(1, 1, 31));
        assert!(!interrupt(6, 8, 8));
        assert!(!interrupt(6, 0, 0));
        assert!(interrupt(5, 0, 0));
    }
}
