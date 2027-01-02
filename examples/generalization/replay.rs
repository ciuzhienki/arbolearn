//! Test the largest budget loss on each affected task. The full replay checks all paired decisions.

use super::{BUDGET, Measurement, Panel, Result, SEEDS, Trial, games, tasks};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

pub(super) const PANELS: [(u64, &str, usize); 7] = [
    (super::DEVELOPMENT, "development.csv", 47),
    (super::HELD_OUT, "held-out.csv", 42),
    (super::ALPHA, "alpha.csv", 36),
    (1_873_000, "replication/panel-1873000.csv", 44),
    (1_874_000, "replication/panel-1874000.csv", 32),
    (1_875_000, "replication/panel-1875000.csv", 39),
    (1_876_000, "replication/panel-1876000.csv", 38),
];

// Keep one regression per task, breaking ties by the earliest seed. The full test derives both bounds again.
// Each case gives the minimum score at 32 visits and the maximum loss relative to one visit.
const LOSSES: [(&str, u64, f64, f64); 8] = [
    ("cue-blind", 720_000, 0., 1.),
    ("take-away", 720_021, 0., 1.),
    ("slippery", 720_027, 0., 1.),
    ("learned-slippery", 720_027, 0., 1.),
    ("cliff-primitive", 820_004, -163., 128.),
    ("private-reporter", 820_012, 0.440625, 0.459375),
    ("cliff-transfer", 1_876_012, -149., 135.),
    ("public-guesser", 1_876_021, 0.489453125, 0.510546875),
];

#[derive(Clone, Copy)]
struct Case {
    seed: u64,
    first: f64,
    full: f64,
}

impl Case {
    fn loss(self) -> f64 {
        self.first - self.full
    }

    fn accepts(self, first: f64, full: f64) -> bool {
        // A remaining loss may neither grow nor lower the larger budget's score.
        let tol = 64. * f64::EPSILON * (1. + self.first.abs() + self.full.abs());
        first.is_finite()
            && full.is_finite()
            && (full + tol >= first
                || (full + tol >= self.full && full - first + tol >= self.full - self.first))
    }
}

#[test]
fn a_smaller_loss_can_hide_a_lower_score() {
    let old = Case {
        seed: 0,
        first: 5.,
        full: 3.,
    };
    assert!(old.accepts(5., 3.));
    assert!(old.accepts(5., 4.));
    assert!(old.accepts(4., 4.));
    assert!(!old.accepts(3., 2.));
    assert!(!old.accepts(6., 3.));
    assert!(!old.accepts(5., f64::INFINITY));
}

#[derive(Default)]
pub(super) struct History {
    cases: BTreeMap<String, Vec<Case>>,
    checked: RefCell<BTreeSet<String>>,
    complete: bool,
}

fn parse(line: &str) -> Result<(&str, u64, u32, f64)> {
    let mut cells = line.split(',');
    let task = cells.next().ok_or("missing task")?;
    let seed = cells.next().ok_or("missing seed")?.parse()?;
    let visits = cells.next().ok_or("missing budget")?.parse()?;
    let score: f64 = cells.next().ok_or("missing score")?.parse()?;
    if !score.is_finite() {
        return Err("nonfinite score".into());
    }
    Ok((task, seed, visits, score))
}

impl History {
    fn read(text: &str, first: u64) -> Result<Self> {
        let mut history = Self {
            complete: true,
            ..Self::default()
        };
        let mut rows = text.lines().skip(1);
        let mut expected = BTreeMap::new();
        while let Some(line) = rows.next() {
            let (task, seed, one, low) = parse(line)?;
            let (peer, paired, visits, full) = parse(rows.next().ok_or("unpaired result")?)?;
            assert_eq!((task, seed, one, visits), (peer, paired, 1, BUDGET));
            let cursor = expected.entry(task).or_insert(first);
            assert_eq!(seed, *cursor);
            *cursor += 1;
            let cases = history.cases.entry(task.to_owned()).or_default();
            cases.push(Case {
                seed,
                first: low,
                full,
            });
        }
        assert_eq!(expected.len(), 14);
        assert!(expected.values().all(|&last| last == first + SEEDS));
        Ok(history)
    }

    pub(super) fn check(
        &self,
        task: &str,
        evaluate: &mut impl FnMut(Trial) -> Result<Measurement>,
    ) -> Result<()> {
        let Some(cases) = self.cases.get(task) else {
            // The ordinary regression set includes only tasks with previous losses.
            assert!(!self.complete, "missing task {task} in the full archive");
            return Ok(());
        };
        assert!(self.checked.borrow_mut().insert(task.to_owned()));
        for old in cases {
            let seed = old.seed;
            let first = evaluate(Trial { seed, budget: 1 })?.score;
            let full = evaluate(Trial {
                seed,
                budget: BUDGET,
            })?
            .score;
            assert!(
                old.accepts(first, full),
                "{task} seed {seed} had {} -> {} and now {first} -> {full}",
                old.first,
                old.full
            );
        }
        Ok(())
    }

    fn replay(self, first: u64) -> Result<()> {
        let panel = Panel {
            first,
            history: Some(self),
            csv: true,
            exact: false,
            timing: false,
        };
        tasks::run(&panel)?;
        games::run(&panel)?;
        let history = panel.history.ok_or("missing history")?;
        assert_eq!(history.checked.borrow().len(), history.cases.len());
        Ok(())
    }
}

#[test]
fn larger_budget_replays_recorded_losses() -> Result<()> {
    let mut tested = 0;
    for (first, ..) in PANELS {
        let mut history = History::default();
        for (task, seed, floor, loss) in LOSSES {
            if (first..first + SEEDS).contains(&seed) {
                let case = Case {
                    seed,
                    first: floor + loss,
                    full: floor,
                };
                assert!(history.cases.insert(task.to_owned(), vec![case]).is_none());
            }
        }
        if !history.cases.is_empty() {
            tested += history.cases.len();
            history.replay(first)?;
        }
    }
    assert_eq!(tested, LOSSES.len());
    Ok(())
}

#[test]
#[ignore = "requires all archived panels and a release build for the complete replay"]
fn no_new_budget_losses() -> Result<()> {
    let mut worst = BTreeMap::<String, Case>::new();
    for (first, file, expected) in PANELS {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("docs/performance/generalization")
            .join(file);
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("restore the archived generalization panel {file} ({e})"))?;
        let history = History::read(&text, first)?;
        let mut losses = 0;
        for (task, cases) in &history.cases {
            for &case in cases.iter().filter(|case| case.loss() > 0.) {
                losses += 1;
                let previous = worst.entry(task.clone()).or_insert(case);
                if case.loss() > previous.loss() {
                    *previous = case;
                }
            }
        }
        assert_eq!(losses, expected, "{file}");
        history.replay(first)?;
    }
    for (task, seed, floor, loss) in LOSSES {
        let case = worst.remove(task).ok_or("missing loss")?;
        assert_eq!(case.seed, seed, "{task}");
        assert!((case.full - floor).abs() < 1e-12 && (case.loss() - loss).abs() < 1e-12);
    }
    assert!(worst.is_empty());
    Ok(())
}
