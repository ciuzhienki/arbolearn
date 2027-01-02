//! Test whether one more observed backup separates the leading action.
//! No task, verifier, or continuation beyond the pilot enters the gate.

use super::{
    CAP, Decision, Fit, Horizon, Result, SMALL, TASKS, Tree, Trial, audit, forced, initial, read,
    search, start,
};
use arbolearn::{
    root::{Rule, TreeRule},
    search::{NodeKind, RevaluedAction},
};
use std::{
    io::{self, Write},
    num::NonZeroU32,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Evidence {
    Forced,
    Missing,
    Shallow,
    Compared { lower: f64, rival: f64 },
}

impl Evidence {
    pub(super) fn freeze(self) -> bool {
        // Enlarge both intervals by one representable step at the comparison.
        matches!(self, Self::Compared { lower, rival } if lower.next_down() > rival.next_up())
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Forced => "forced",
            Self::Missing => "missing",
            Self::Shallow => "shallow",
            Self::Compared { .. } if self.freeze() => "separate",
            Self::Compared { .. } => "overlap",
        }
    }
}

// The leader's worst empirical value at depths one and two must exceed each rival's best.
fn compare(values: impl Iterator<Item = [f64; 2]> + Clone) -> Result<Evidence> {
    let (leader, [one, two]) = values
        .clone()
        .enumerate()
        .max_by(|(_, [a, _]), (_, [b, _])| a.total_cmp(b))
        .ok_or("no visited action")?;
    let rival = values
        .enumerate()
        .filter_map(|(i, [a, b])| (i != leader).then_some(a.max(b)))
        .reduce(f64::max)
        .ok_or("no competitor")?;
    Ok(Evidence::Compared {
        lower: one.min(two),
        rival,
    })
}

fn assess(tree: &Tree) -> Result<Evidence> {
    Ok(inspect(tree)?.0)
}

type Row = RevaluedAction<usize, f64, 2>;

// The tail experiment reuses these columns without a second replay or access to the later continuation.
pub(super) fn inspect(tree: &Tree) -> Result<(Evidence, Vec<Row>)> {
    assert!(tree.drained());
    let out = tree.outcome();
    let mut width = 0;
    let mut shallow = false;
    for edge in out.allowed_edges() {
        width += 1;
        // A zero prior can leave a permitted action unvisited throughout halving.
        let (Some(node), Some(backup)) = (edge.child, edge.backup()) else {
            return Ok((Evidence::Missing, Vec::new()));
        };
        if backup.discount > 0.
            && (node.kind() != NodeKind::Terminal || node.bootstrapped())
            && node.visits() == 0
        {
            shallow = true;
        }
    }
    if shallow {
        return Ok((Evidence::Shallow, Vec::new()));
    }
    // Keep rewards, discounts, and observed chance probabilities. At depth two, replace the first prediction.
    let rule = TreeRule::from(Rule::Visits);
    let one = NonZeroU32::MIN;
    let rows = out.revalue_many([
        rule.with_horizon(one),
        rule.with_horizon(one.saturating_add(1)),
    ])?;
    assert_eq!(rows.len(), width);
    Ok((compare(rows.iter().map(|row| row.values))?, rows))
}

struct Panel {
    width: usize,
    evidence: Evidence,
    // Each entry includes its own pilot. No separate eight-visit schedule.
    decisions: [Decision; 4],
}

const ARMS: [&str; 4] = ["prefix", "full", "freeze", "gate"];

fn panel(fit: &Fit, trial: &Trial) -> Result<Panel> {
    let mask = fit
        .menu
        .candidate_mask(&trial.forecast)?
        .collect::<Vec<_>>();
    let width = mask.iter().filter(|&&on| on).count();
    if width == 1 {
        return Ok(Panel {
            width,
            evidence: Evidence::Forced,
            decisions: [forced(&mask)?; 4],
        });
    }
    let (mut model, root) = initial(fit, trial, mask.len())?;
    let mut tree = start(&root, &mask, CAP, None)?;
    audit::advance(&mut tree, &mut model, SMALL)?;
    let evidence = assess(&tree)?;
    let prefix = read(&tree, model.counts().recurrent_rows)?;
    if evidence.freeze() {
        assert_eq!(tree.freeze_horizon()?, NonZeroU32::new(prefix.depth));
    }
    audit::advance(&mut tree, &mut model, CAP)?;
    let gate = read(&tree, model.take_counts().recurrent_rows)?;
    drop(tree);

    // Independent controls are run only after committing the action.
    let full = search(&mut model, &root, &mask, CAP, Horizon::Full)?;
    let freeze = search(&mut model, &root, &mask, CAP, Horizon::Freeze)?;
    assert_eq!(gate, if evidence.freeze() { freeze } else { full });
    assert_eq!(prefix.depth, freeze.depth);
    Ok(Panel {
        width,
        evidence,
        decisions: [prefix, full, freeze, gate],
    })
}

pub(super) fn base(id: usize, stream: u64) -> u64 {
    0x6761_7465_0000_0000 + id as u64 * 1_000_000 + stream * 4096
}

#[test]
#[ignore = "independent fits for selective depth freezing from an eight-visit prefix"]
fn gate_depth_panel() -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "gate_panel,task,stream,offset,width,reason,lower,rival,arm,visits,rows,depth,action,regret"
    )?;
    for (id, task) in TASKS.into_iter().enumerate() {
        for stream in 0..32 {
            let base = base(id, stream);
            let fit = Fit::new(task, base)?;
            for offset in 0..128 {
                let trial = task.trial(base + 1024 + offset)?;
                let result = panel(&fit, &trial)?;
                let endpoints = match result.evidence {
                    Evidence::Compared { lower, rival } => format!("{lower},{rival}"),
                    _ => "-,-".to_owned(),
                };
                for (arm, d) in ARMS.into_iter().zip(result.decisions) {
                    writeln!(
                        out,
                        "gate_panel,{task:?},{stream},{offset},{},{},{endpoints},{arm},{},{},{},{},{}",
                        result.width,
                        result.evidence.label(),
                        d.visits,
                        d.rows,
                        d.depth,
                        d.action,
                        trial.regret(d.action)?
                    )?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

#[test]
fn gate_requires_strict_separation_in_either_order_and_scale() -> Result<()> {
    for unit in [2f64.powi(-400), 1., 2f64.powi(400)] {
        let lead = [4. * unit, 3. * unit];
        let weak = [unit, 2. * unit];
        for values in [[lead, weak], [weak, lead]] {
            assert!(compare(values.into_iter())?.freeze());
        }
        for high in [3. * unit, (3. * unit).next_down(), 3.5 * unit, 5. * unit] {
            assert!(!compare([lead, weak, [unit, high]].into_iter())?.freeze());
        }
        assert!(!compare([lead, [4. * unit, unit]].into_iter())?.freeze());
    }
    Ok(())
}

#[test]
fn gate_checks_unvisited_actions_and_replays_chance_rewards() -> Result<()> {
    use arbolearn::model::{Prediction, Transition};

    let root = Prediction::Decision {
        handle: 0,
        player: 0,
        value: 0.,
        actions: vec![0, 1, 2],
        priors: vec![1., 1., 0.],
    };
    for include_zero in [false, true] {
        let mut tree = start(&root, &[true, true, include_zero], CAP, None)?;
        let mut requests = Vec::new();
        tree.step(2, &mut requests);
        assert_eq!(requests.len(), 2);
        for r in requests.drain(..) {
            let child = if r.state.action == 0 {
                Prediction::Chance {
                    handle: 1,
                    value: 8.,
                    outcomes: vec![(0, 1.)],
                }
            } else {
                Prediction::Terminal(2.)
            };
            tree.resolve(
                r.token,
                &Transition {
                    child,
                    reward: 1.,
                    discount: 0.5,
                },
            )?;
        }
        assert_eq!(
            assess(&tree)?,
            if include_zero {
                Evidence::Missing
            } else {
                Evidence::Shallow
            }
        );
        tree.step(2, &mut requests);
        assert_eq!(requests.len(), 1);
        let next = requests.pop().ok_or("missing chance outcome")?;
        assert_eq!(next.state.parent, 1);
        tree.resolve(
            next.token,
            &Transition {
                reward: 3.,
                discount: 0.25,
                child: Prediction::Terminal(4.),
            },
        )?;
        // Root action 0 has [5, 3] and the terminal alternative has [2, 2].
        let expected = if include_zero {
            Evidence::Missing
        } else {
            Evidence::Compared {
                lower: 3.,
                rival: 2.,
            }
        };
        assert_eq!(assess(&tree)?, expected);
        assert_eq!(tree.outcome().visits(), (4, 4));
    }
    Ok(())
}

#[test]
fn gate_misses_a_reversal_at_the_fifth_transition() -> Result<()> {
    // This was the largest loss against full depth. The fitted reward repeats forever, so the change in rank needs no new independent samples.
    let base = base(2, 12);
    let task = crate::Task::Contracts;
    let trial = task.trial(base + 1024 + 40)?;
    let fit = Fit::new(task, base)?;
    let mask = fit
        .menu
        .candidate_mask(&trial.forecast)?
        .collect::<Vec<_>>();
    let (mut model, root) = initial(&fit, &trial, mask.len())?;
    let mut tree = start(&root, &mask, CAP, None)?;
    audit::advance(&mut tree, &mut model, SMALL)?;
    let Evidence::Compared { lower, rival } = assess(&tree)? else {
        return Err("missing return ranges".into());
    };
    assert!((lower - 6.69375).abs() < 1e-9 && (rival - 6.3).abs() < 1e-9);
    let prefix = read(&tree, model.counts().recurrent_rows)?;
    assert_eq!((prefix.action, prefix.depth), (5, 3));
    audit::advance(&mut tree, &mut model, CAP)?;
    let full = read(&tree, model.take_counts().recurrent_rows)?;
    let frozen = search(&mut model, &root, &mask, CAP, Horizon::Freeze)?;
    assert_eq!((full.action, frozen.action), (7, 5));
    assert!((trial.regret(5)? - trial.regret(7)? - 3.43423848903125).abs() < 1e-9);

    // Compare single-path backups on one tree before mixing shorter predictions into the search means.
    let rules = [0, 1, 2, 3, 4]
        .map(|d| TreeRule::from(Rule::Visits).with_horizon(NonZeroU32::MIN.saturating_add(d)));
    let rows = tree.outcome().revalue_many(rules)?;
    for (action, critic, reward) in [(5, 12., 11.), (7, 11., 13.)] {
        let row = rows
            .iter()
            .find(|r| r.action == action)
            .ok_or("absent contract")?;
        assert!(row.visits >= 5);
        for (n, q) in (0..5).zip(row.values) {
            let expected = 9. * (reward + 0.9_f64.powi(n) * (critic - reward)) / 16.;
            assert!((expected - q).abs() < 1e-9);
        }
    }
    Ok(())
}

#[test]
#[ignore = "refit and replay every disagreement in the independent gate panel"]
fn replay_gate_disagreements() -> Result<()> {
    let archive = crate::tests::archived("docs/performance/budget/menus/gate-cases.csv")?;
    let mut cases = archive.lines();
    assert_eq!(
        cases.next(),
        Some(
            "task,stream,offset,reason,prefix,full,freeze,gate,full_minus_prefix,freeze_minus_full"
        )
    );
    assert_eq!(cases.clone().count(), 1871);
    let mut cases = cases.peekable();
    for (id, task) in TASKS.into_iter().enumerate() {
        for stream in 0..32 {
            let prefix = format!("{task:?},{stream},");
            if !cases.peek().is_some_and(|s| s.starts_with(&prefix)) {
                continue;
            }
            let base = base(id, stream);
            let fit = Fit::new(task, base)?;
            let mut previous = None;
            while let Some(row) = cases.next_if(|s| s.starts_with(&prefix)) {
                let mut fields = row.strip_prefix(&prefix).ok_or("invalid case")?.split(',');
                let offset = fields.next().ok_or("missing offset")?.parse::<u64>()?;
                assert!(offset < 128 && previous.is_none_or(|n| n < offset), "{row}");
                previous = Some(offset);
                let trial = task.trial(base + 1024 + offset)?;
                let result = panel(&fit, &trial)?;
                assert_eq!(fields.next(), Some(result.evidence.label()), "{row}");
                for (name, d) in ARMS.into_iter().zip(result.decisions) {
                    let expected = fields.next().ok_or("missing action")?.parse::<usize>()?;
                    assert_eq!(d.action, expected, "{name} {row}");
                }
                let [pilot, full, frozen, _] = result.decisions;
                assert!(pilot.action != full.action || frozen.action != full.action);
                for (a, b) in [(full, pilot), (frozen, full)] {
                    let delta = trial.regret(a.action)? - trial.regret(b.action)?;
                    let expected = fields.next().ok_or("missing delta")?.parse::<f64>()?;
                    assert!((delta - expected).abs() <= 1e-9, "{row}");
                }
                assert!(fields.next().is_none());
            }
        }
    }
    assert!(cases.next().is_none());
    Ok(())
}
