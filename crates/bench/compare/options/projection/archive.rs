//! Check the published CSV without running a learner or simulator.

use super::{BTreeMap, Result};
use std::{collections::BTreeSet, path::Path};

type Table<'a> = BTreeMap<(&'a str, usize, &'a str), Row<'a>>;

const TASKS: [&str; 14] = [
    "dry-bend",
    "dry-cliff",
    "dry-middle",
    "dry-open",
    "dry-source",
    "key-hidden",
    "key-visible",
    "slippery-bend",
    "slippery-cliff",
    "slippery-large",
    "slippery-middle",
    "slippery-open",
    "slippery-source",
    "slippery-standard",
];

struct Row<'a>(BTreeMap<&'a str, &'a str>);

impl<'a> Row<'a> {
    fn text(&self, field: &str) -> Result<&'a str> {
        self.0
            .get(field)
            .copied()
            .ok_or_else(|| format!("missing {field}").into())
    }

    fn n(&self, field: &str) -> Result<usize> {
        Ok(self.text(field)?.parse()?)
    }

    fn x(&self, field: &str) -> Result<f64> {
        let number: f64 = self.text(field)?.parse()?;
        assert!(number.is_finite());
        Ok(number)
    }

    fn cost(&self, prefix: &str, count: usize, review: bool, arm: &str) -> Result<()> {
        let read = |field| self.n(&format!("{prefix}{field}"));
        assert_eq!(
            self.n(if prefix.is_empty() {
                "test_n"
            } else {
                "validation_n"
            })?,
            count
        );
        let steps = read("steps")?;
        assert!((count..=count * 64).contains(&steps));
        let starts = read("starts")?;
        let decisions = read("decisions")?;
        let inside = read("option_steps")?;
        let queries = read("queries")?;
        assert!((count..=steps).contains(&decisions));
        assert_eq!(steps + starts, decisions + inside);
        assert!(read("active")? <= starts.min(count));
        assert_eq!(read("active")? == 0, starts == 0);
        assert_eq!(starts == 0, inside == 0);
        assert!(starts <= read("offers")? && read("offers")? <= decisions);
        assert!((inside..=inside + starts).contains(&queries));
        if matches!(arm, "u" | "p" | "g") {
            assert_eq!(read("offers")?, 0);
        }
        if review {
            let checks = read("checks")?;
            let interruptions = read("interrupts")?;
            assert!(interruptions <= starts && interruptions <= checks);
            assert!(inside + interruptions <= queries);
            assert!(checks + starts <= inside + interruptions);
            match arm {
                "p" | "l" => assert_eq!(checks, 0),
                "s" => assert!(checks <= starts),
                "r" => assert!(checks <= 6 * starts),
                "f" => assert_eq!(decisions + checks, steps + interruptions),
                _ => return Err("unknown review".into()),
            }
        }
        Ok(())
    }
}

fn table<'a>(source: &'a str, start: usize, arms: &[&str]) -> Result<Table<'a>> {
    let mut lines = source.lines();
    let header = lines
        .next()
        .ok_or("no header")?
        .split(',')
        .collect::<Vec<_>>();
    assert_eq!(header.iter().collect::<BTreeSet<_>>().len(), header.len());
    let mut table = BTreeMap::new();
    for line in lines {
        let fields = line.split(',');
        assert_eq!(fields.clone().count(), header.len());
        let row = Row(header.iter().copied().zip(fields).collect());
        let key = (row.text("task")?, row.n("block")?, row.text("arm")?);
        assert!(TASKS.contains(&key.0));
        assert!((start..start + 4).contains(&key.1) && arms.contains(&key.2));
        assert!(table.insert(key, row).is_none());
    }
    assert_eq!(table.len(), TASKS.len() * 4 * arms.len());
    Ok(table)
}

fn check(rows: &Table<'_>, review: bool) -> Result<()> {
    for (&(task, block, arm), row) in rows {
        let get = |label| rows.get(&(task, block, label)).ok_or("missing paired arm");
        let p = get("p")?;
        let base = if review { p } else { get(row.text("base")?)? };
        let other = if review { get("l")? } else { get("w")? };
        let close = |x: f64, y: f64| (x - y).abs() <= 1e-10 * (1. + y.abs());
        assert_eq!(row.n("train_steps")?, p.n("train_steps")?);
        assert!((4096..=4096 * 64).contains(&row.n("train_steps")?));
        assert_eq!(row.n("validation_n")?, 256);
        row.cost("", 1024, review, arm)?;
        let seed = block * 100_000 + 20_000;
        assert!((seed..seed + 1024).contains(&row.n("worst_seed")?));
        assert_eq!(row.n("wins")? + row.n("ties")? + row.n("losses")?, 1024);
        assert_eq!(row.x("worst_delta")? < 0., row.n("losses")? > 0);
        assert_eq!(row.x("worst_delta")? > 0., row.n("wins")? == 1024);
        assert!(row.x("se")? >= 0.);
        assert!(row.n("timeouts")? <= row.n("failures")? && row.n("failures")? <= 1024);
        if !task.ends_with("cliff") {
            assert_eq!(row.x("raw")? * 1024., (1024 - row.n("failures")?) as f64);
        }
        let value = row.x("j")?;
        assert!(close(row.x("delta")?, value - base.x("j")?));
        let contrast = if review { "vs_l" } else { "vs_w" };
        assert!(close(row.x(contrast)?, value - other.x("j")?));
        assert!(row.x(&format!("{contrast}_se"))? >= 0.);
        let better = row.n(&format!("{contrast}_wins"))?;
        let worse = row.n(&format!("{contrast}_losses"))?;
        assert!(better + worse <= 1024);
        if arm == other.text("arm")? {
            assert_eq!(better + worse, 0);
        }
        if arm == base.text("arm")? {
            assert_eq!(row.n("ties")?, 1024);
            assert_eq!(row.x("validation_gain")?, 0.);
        }
        let selected = if review {
            row.cost("validation_", 256, true, arm)?;
            let mut best = ("p", 0.);
            for candidate in ["l", "s", "r"] {
                let gain = get(candidate)?.x("validation_gain")?;
                if gain > best.1 {
                    best = (candidate, gain);
                }
            }
            assert!(row.n("recovered")? <= other.n("losses")?.min(better));
            assert!(row.n("forgone")? <= other.n("wins")?.min(worse));
            if arm != "p" {
                for field in ["active", "validation_active"] {
                    assert_eq!(row.n(field)?, other.n(field)?);
                }
                assert!(row.n("wins")? + row.n("losses")? <= row.n("active")?);
                assert!(better + worse <= row.n("interrupts")?);
            }
            if matches!(arm, "p" | "f") {
                assert_eq!(row.n("ties")?, 1024);
                assert_eq!(row.x("validation_gain")?, 0.);
                assert_eq!((better, worse), (other.n("losses")?, other.n("wins")?));
                assert_eq!((row.n("recovered")?, row.n("forgone")?), (better, worse));
                for field in ["validation_steps", "steps", "failures", "timeouts", "raw"] {
                    assert_eq!(row.text(field)?, p.text(field)?);
                }
            }
            best.0
        } else {
            let expected = match arm {
                "u" => ("u", "u"),
                "p" => ("p", "u"),
                "g" => ("g", "p"),
                "w" => ("g", "g"),
                "l" | "n" => ("p", "p"),
                _ => return Err("unknown view".into()),
            };
            assert_eq!((row.text("actor")?, row.text("base")?), expected);
            assert!((256..=256 * 64).contains(&row.n("validation_steps")?));
            assert!(row.n("validation_active")? <= 256);
            for field in ["p_keys", "p_covered", "g_keys", "g_covered"] {
                assert_eq!(row.n(field)?, p.n(field)?);
            }
            assert!(row.n("p_covered")? <= row.n("p_keys")?);
            assert!(row.n("g_covered")? <= row.n("g_keys")?);
            if matches!(arm, "w" | "l" | "n") {
                assert!(row.n("wins")? + row.n("losses")? <= row.n("active")?);
            } else {
                assert_eq!(row.n("validation_active")?, 0);
            }
            if row.x("validation_gain")? > 0. {
                arm
            } else {
                row.text("actor")?
            }
        };
        assert_eq!(row.text("selected")?, selected);
    }
    Ok(())
}

#[test]
#[ignore = "requires the archived projection panels"]
fn verify() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("docs/performance/generalization/option-projection");
    for start in [2001, 2005, 2009, 2013, 2101, 2105, 2109, 2113] {
        let load = |dir: &str| {
            let file = format!("{dir}/{start}-{}.csv", start + 3);
            std::fs::read_to_string(root.join(&file))
                .map_err(|error| format!("restore the archived projection panel {file} ({error})"))
        };
        let review = load("review")?;
        let current = table(&review, start, &["p", "l", "s", "r", "f"])?;
        check(&current, true)?;
        if start < 2100 {
            let original = load("views")?;
            let previous = table(&original, start, &["u", "p", "g", "w", "l", "n"])?;
            check(&previous, false)?;
            for (key, before) in &previous {
                if !matches!(key.2, "p" | "l") {
                    continue;
                }
                let after = current.get(key).ok_or("missing replay")?;
                for field in [
                    "train_steps",
                    "validation_steps",
                    "validation_active",
                    "raw",
                    "j",
                    "steps",
                    "decisions",
                    "offers",
                    "queries",
                    "starts",
                    "option_steps",
                    "active",
                    "failures",
                    "timeouts",
                ] {
                    assert_eq!(before.text(field)?, after.text(field)?, "{key:?} {field}");
                }
                if key.2 == "l" {
                    for field in [
                        "validation_gain",
                        "delta",
                        "se",
                        "wins",
                        "ties",
                        "losses",
                        "worst_seed",
                        "worst_delta",
                    ] {
                        assert_eq!(before.text(field)?, after.text(field)?, "{key:?} {field}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn validation_and_test_costs_use_distinct_episode_counts() -> Result<()> {
    let row = Row(BTreeMap::from([
        ("validation_n", "1"),
        ("validation_steps", "3"),
        ("validation_decisions", "2"),
        ("validation_offers", "1"),
        ("validation_starts", "1"),
        ("validation_option_steps", "2"),
        ("validation_queries", "3"),
        ("validation_active", "1"),
        ("validation_checks", "2"),
        ("validation_interrupts", "1"),
        ("test_n", "2"),
        ("steps", "4"),
        ("decisions", "3"),
        ("offers", "1"),
        ("starts", "1"),
        ("option_steps", "2"),
        ("queries", "2"),
        ("active", "1"),
        ("checks", "1"),
        ("interrupts", "0"),
    ]));
    row.cost("validation_", 1, true, "f")?;
    row.cost("", 2, true, "f")
}
