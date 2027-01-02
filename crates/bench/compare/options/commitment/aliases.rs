//! A known primitive duplicate, crossed with a change in its total prior.

use super::{
    FiniteModel, GAMMA, InferenceCounts, Mdp, Measured, Noise, Plan, Planner, Result, Skills,
    VISITS, View, Write, model::Graphs, score, study,
};
use arbolearn::search::ActionStats;

const COPY: usize = 4;

struct Menu {
    extra: Mdp,
    split: Vec<Vec<f64>>,
    doubled: Vec<Vec<f64>>,
    projected: Vec<Vec<f64>>,
}

impl Menu {
    // The intervention, not a fit to a finite data set, declares this
    // equivalence. Never group a real option with its first command.
    fn new(fit: &Mdp, graphs: &Graphs, label: usize) -> Result<Self> {
        let mut rows = Vec::new();
        let mut split = Vec::new();
        let mut doubled = Vec::new();
        let mut projected = Vec::new();
        for s in 0..fit.states() {
            let enabled = graphs.alias.outcomes(s, COPY).is_some();
            let mut slots = Vec::new();
            let mut weights = vec![0.; COPY + 1];
            let mut mass = weights.clone();
            let mut unit = weights.clone();
            for a in 0..=COPY {
                let class = if a == COPY && enabled { label } else { a };
                let dist = fit.outcomes(s, class).unwrap_or_default();
                slots.push(dist.to_vec());
                if !dist.is_empty() {
                    let w = if enabled && class == label { 0.5 } else { 1. };
                    *weights.get_mut(a).ok_or("bad slot")? = w;
                    *mass.get_mut(class).ok_or("bad class")? += 1.;
                    *unit.get_mut(class).ok_or("bad class")? += w;
                }
            }
            // mixture_union expects probabilities, even when only the support matters.
            let total: f64 = unit.iter().sum();
            for p in unit.iter_mut().filter(|p| **p > 0.) {
                *p /= total;
            }
            split.push(weights);
            doubled.push(mass);
            projected.push(unit);
            rows.push(slots);
        }
        let extra = Mdp::new(fit.start(), rows)?;
        for s in 0..fit.states() {
            for &a in fit.legal(s).ok_or("missing menu")? {
                assert_eq!(extra.outcomes(s, a), graphs.primitive.outcomes(s, a));
            }
            if let Some(copy) = extra.outcomes(s, COPY) {
                assert_eq!(Some(copy), extra.outcomes(s, label));
            }
            assert_eq!(extra.legal(s), graphs.alias.legal(s));
            if label == 2 {
                assert_eq!(extra.outcomes(s, COPY), graphs.alias.outcomes(s, COPY));
            }
        }
        Ok(Self {
            extra,
            split,
            doubled,
            projected,
        })
    }
}

#[derive(Debug, PartialEq)]
struct Root {
    stats: Vec<ActionStats<usize, f64>>,
    picks: [usize; 3],
    cut: u32,
}

impl Root {
    fn read(
        play: Option<usize>,
        stats: Vec<ActionStats<usize, f64>>,
        width: usize,
    ) -> Result<Self> {
        let mut counts = Vec::new();
        let mut cut = 0;
        let mut all = None;
        let mut pair = None;
        for r in &stats {
            assert_eq!(r.visits, r.new_visits);
            if r.visits == 0 {
                continue;
            }
            counts.push(r.visits);
            let q = r.value.ok_or("missing Q")?;
            let consider = |best: &mut Option<(f64, usize)>| {
                if best.is_none_or(|(v, a)| q > v || (q == v && r.action < a)) {
                    *best = Some((q, r.action));
                }
            };
            consider(&mut all);
            if r.visits > 2 {
                cut |= 1 << r.action;
                consider(&mut pair);
            }
        }
        counts.sort_unstable();
        match width {
            4 => assert_eq!(counts, [2, 2, 6, 6]),
            5 => assert_eq!(counts, [1, 1, 1, 6, 7]),
            _ => return Err("unexpected root width".into()),
        }
        let picks = [
            play.ok_or("no recommendation")?,
            all.ok_or("no visited slots")?.1,
            pair.ok_or("empty cut")?.1,
        ];
        Ok(Self { stats, picks, cut })
    }
}

#[derive(Debug, PartialEq)]
struct Run {
    roots: Vec<Option<Root>>,
    counts: InferenceCounts,
}

impl Run {
    fn search(graph: &FiniteModel, menu: &Mdp, seed: u64) -> Result<Self> {
        let mut planner = Planner::new(Measured::new(graph), VISITS);
        planner.spec.noise = Noise::Zero;
        let mut roots = Vec::new();
        for s in 0..menu.states() {
            let live = menu.legal(s).ok_or("missing menu")?;
            if live.is_empty() {
                roots.push(None);
                continue;
            }
            let observation = View::new(s, live);
            let mut result = planner
                .recurrent()
                .inspect([(seed + 50_000 + s as u64, &observation)], |_, out| {
                    Root::read(out.played_action(), out.actions(), live.len())
                })?;
            roots.push(Some(result.pop().ok_or("missing root")??));
        }
        let counts = planner.evaluator.counts();
        assert_eq!(counts.initial_rows, roots.iter().flatten().count());
        Ok(Self { roots, counts })
    }

    fn append(
        &self,
        row: &mut String,
        label: usize,
        skill: &Skills<usize>,
        truth: &Mdp,
        project: fn(View) -> View,
    ) -> Result<()> {
        write!(row, ",{},", self.counts.recurrent_rows)?;
        for r in &self.roots {
            row.push(match r {
                Some(root) => char::from_digit(root.cut, 32).ok_or("bad finalist mask")?,
                None => 'x',
            });
        }
        for index in 0..3 {
            let choices = self
                .roots
                .iter()
                .map(|r| r.as_ref().and_then(|root| root.picks.get(index).copied()))
                .collect();
            let mut plan = Plan {
                choices,
                counts: self.counts,
            };
            write!(row, ",{}", plan.labels()?)?;
            for a in plan.choices.iter_mut().flatten() {
                if *a == COPY {
                    *a = label;
                }
            }
            let frozen = score::Frozen {
                skill,
                plan: &plan,
                commit: false,
            };
            write!(row, ",{}", frozen.exact(truth, project)?.value)?;
        }
        Ok(())
    }
}

pub(super) struct Panel {
    baseline: Run,
    others: Vec<(usize, [Run; 4])>,
}

pub(super) fn freeze(fit: &Mdp, graphs: &Graphs, block: u64) -> Result<Panel> {
    let seed = block * 100_000;
    let base = &graphs.primitive;
    let estimates = &graphs.values;
    let baseline = Run::search(&FiniteModel::new(base, GAMMA, Some(estimates))?, base, seed)?;
    let rotate = match (block - 221) % 3 {
        0 => 0,
        1 => 1,
        _ => 3,
    };
    let mut others = Vec::new();
    for label in [2, rotate] {
        let menu = Menu::new(fit, graphs, label)?;
        let reduced = menu.extra.mixture_union(&[&menu.projected])?;
        let weighted = |mdp: &Mdp, row: &[Vec<f64>]| {
            Run::search(
                &FiniteModel::with_policy(mdp, GAMMA, estimates, row)?,
                mdp,
                seed,
            )
        };
        let c = weighted(&reduced, &menu.projected)?;
        assert_eq!(c, baseline, "projection changed a search at label {label}");
        let w = weighted(&reduced, &menu.doubled)?;
        let s = weighted(&menu.extra, &menu.split)?;
        let extra = FiniteModel::new(&menu.extra, GAMMA, Some(estimates))?;
        let x = Run::search(&extra, &menu.extra, seed)?;
        let r = Run::search(&extra, base, seed)?;
        others.push((label, [w, s, x, r]));
    }
    Ok(Panel { baseline, others })
}

impl Panel {
    pub(super) fn report(
        &self,
        prefix: &str,
        skill: &Skills<usize>,
        truth: &Mdp,
        project: fn(View) -> View,
    ) -> Result<()> {
        for (label, runs) in &self.others {
            let mut row = format!(
                "{prefix},{label},{VISITS},{}",
                self.baseline.counts.initial_rows
            );
            for run in std::iter::once(&self.baseline).chain(runs) {
                run.append(&mut row, *label, skill, truth, project)?;
            }
            println!("{row}");
        }
        Ok(())
    }
}

pub(super) fn header() {
    let mut header = String::from("task,block,first,episodes,steps,outcomes,label,visits,roots");
    for arm in ["p", "w", "s", "x", "r"] {
        for field in ["rows", "cut", "play", "j", "all", "ja", "pair", "jp"] {
            header.push_str(&format!(",{arm}_{field}"));
        }
    }
    println!("{header}");
}

#[test]
#[ignore = "two smoke fits outside both panels"]
fn smoke() -> Result<()> {
    study(239..=239, true, true)
}

#[test]
#[ignore = "first paired label panel"]
fn first() -> Result<()> {
    study(221..=228, false, true)
}

#[test]
#[ignore = "replication with no changes"]
fn second() -> Result<()> {
    study(229..=236, false, true)
}
