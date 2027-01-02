//! Compare root choices on exactly the same explored trees.
//! The solver labels are read only after all actions have been selected.

use super::*;

#[path = "changes.rs"]
mod changes;
#[path = "ranking.rs"]
pub(in super::super) mod ranking;
use arbolearn::root::{PriorUpdate, PriorValue, TreePolicy, TreeReadout, TreeRule};

// Inverse temperatures 10 and 20 use the same win/draw/loss scale as the
// leaf values. Freeze the choices before running another training seed.
fn readouts() -> [TreeReadout; NAMES.len() - 1] {
    let keep = TreePolicy::PREDICTED.interior;
    let visits = TreeRule::from(Rule::Visits);
    let greedy = TreeRule::from(Rule::GREEDY);
    let half = visits.with_trace_decay(0.5);
    let tilt = PriorUpdate::new(10.);
    // At most sqrt(0.05 / 2) total variation before taking the mode.
    let limited = tilt.with_max_kl(0.05);
    let reverse = PriorUpdate::reverse_kl(10.);
    // Apply the cost as a transfer in this two-player zero-sum game.
    let charged = |u: PriorUpdate| TreeReadout::regularized(u.with_value(PriorValue::Transfer));
    [
        TreeReadout::prior(keep, 0.),
        TreePolicy::PREDICTED.into(),
        TreeReadout::prior(keep, tilt),
        TreeReadout::prior(keep, 20.),
        TreeReadout::prior(keep, limited),
        TreePolicy::new(half, Rule::Argmax).into(),
        TreeReadout::prior(half, tilt),
        TreeReadout::prior(half, 20.),
        TreeReadout::prior(half, limited),
        TreeReadout::regularized(tilt),
        charged(tilt),
        TreeReadout::regularized(limited),
        charged(limited),
        TreeReadout::prior(keep, reverse),
        TreeReadout::prior(keep, reverse.with_max_kl(0.05)),
        TreeReadout::regularized(reverse),
        charged(reverse),
        // Paired controls change only the weight on a partial decision.
        TreeReadout::prior(visits, tilt),
        TreeReadout::prior(visits.with_prior_coverage(), tilt),
        TreeReadout::prior(greedy, tilt),
        TreeReadout::prior(greedy.with_prior_coverage(), tilt),
        TreeReadout::prior(keep.with_prior_coverage(), tilt),
        TreeReadout::prior(TreeRule::from(tilt).with_prior_coverage(), tilt),
    ]
}

fn choices(tree: &Search<Board>) -> Result<[Move; NAMES.len()]> {
    let out = tree.outcome();
    let mut actions = [out.played_action().ok_or("missing recommendation")?; NAMES.len()];
    let labels = out.tree_targets_many(&readouts())?;
    for (dst, row) in actions.iter_mut().skip(1).zip(labels) {
        *dst = *row
            .select(Selection::Mode, &mut Rng::new(0))
            .ok_or("empty readout")?;
    }
    Ok(actions)
}

const NAMES: [&str; 24] = [
    "played",
    "visited-prior",
    "keep",
    "keep-prior",
    "keep-prior-20",
    "keep-kl",
    "half",
    "half-prior-10",
    "half-prior",
    "half-kl",
    "tree-prior",
    "tree-soft",
    "tree-kl",
    "tree-soft-kl",
    "keep-reverse",
    "keep-reverse-kl",
    "tree-reverse",
    "tree-reverse-soft",
    "visits-prior",
    "covered-visits-prior",
    "greedy-prior",
    "covered-greedy-prior",
    "covered-keep-prior",
    "covered-tree-prior",
];

#[derive(Default)]
struct Scores {
    hits: usize,
    regret: i64,
    gains: usize,
    losses: usize,
    changed: usize,
    recovered: usize,
    dropped: usize,
}

impl Scores {
    fn add(
        &mut self,
        pick: Move,
        baseline: Move,
        value: i32,
        original: i32,
        best: i32,
        previous: Option<i32>,
    ) {
        self.hits += usize::from(value == best);
        self.regret += i64::from(best) - i64::from(value);
        self.gains += usize::from(value > original);
        self.losses += usize::from(value < original);
        self.changed += usize::from(pick != baseline);
        self.recovered += usize::from(previous.is_some_and(|v| v < best) && value == best);
        self.dropped += usize::from(previous == Some(best) && value < best);
    }

    fn report(&self, name: &str, budget: u32, n: usize) {
        let Self {
            hits,
            regret,
            gains,
            losses,
            changed,
            recovered,
            dropped,
        } = self;
        println!(
            "readout={name} budget={budget} optimal={hits}/{n} regret_sum={regret} changed={changed} better={gains} worse={losses} recovered={recovered} dropped={dropped}"
        );
    }
}

// Each column describes a deployable controller. Store all readouts for
// diagnostics, but freeze the much smaller candidate list before fitting.
struct Column {
    name: &'static str,
    visits: u32,
    scores: Scores,
}

struct Panel {
    columns: Vec<Column>,
    rows: Vec<Vec<i32>>,
    changes: Vec<(u32, changes::Changes)>,
}

impl Panel {
    fn measure<M>(
        network: &Prediction<M, Planes>,
        cases: &[Case],
        budgets: &[u32],
        direct: bool,
        views: Views,
    ) -> Result<Self> {
        let positions = positions(Mode::Pgx, cases);
        let mut previous = vec![[None; NAMES.len()]; cases.len()];
        let mut rows = vec![Vec::new(); cases.len()];
        let mut columns = Vec::new();
        let mut changes = Vec::with_capacity(budgets.len());
        let mut last = vec![None; cases.len()];
        if direct {
            let mut scores = Scores::default();
            let actions = direct_views(network, cases, views)?;
            if actions.len() != cases.len() {
                return Err("incomplete direct predictions".into());
            }
            for ((case, row), pick) in cases.iter().zip(&mut rows).zip(actions) {
                let v = score_for(case, pick)?;
                scores.add(pick, pick, v, v, case.best, None);
                row.push(v);
            }
            columns.push(Column {
                name: "direct",
                visits: 0,
                scores,
            });
        }
        for &budget in budgets {
            let audit = Audit::run(
                &positions,
                planner(Model::new(network).with_views(views), Mode::Pgx, budget),
                false,
            )?;
            let mut metrics: [Scores; NAMES.len()] = std::array::from_fn(|_| Scores::default());
            let mut switches = changes::Changes::default();
            for (i, (((case, before), row), old)) in cases
                .iter()
                .zip(&mut previous)
                .zip(&mut rows)
                .zip(&mut last)
                .enumerate()
            {
                let tree = audit.tree(i)?;
                let actions = choices(tree)?;
                let [original, ..] = actions;
                let score = score_for(case, original)?;
                let decision = tree.outcome().audit_action(original, |a| {
                    score_for(case, *a).ok().map(|v| v == case.best)
                })?;
                switches.observe(old, decision);
                for ((counts, prior), pick) in metrics.iter_mut().zip(before).zip(actions) {
                    let v = score_for(case, pick)?;
                    counts.add(pick, original, v, score, case.best, prior.replace(v));
                    if direct {
                        row.push(v);
                    }
                }
            }
            changes.push((budget, switches));
            for (scores, name) in metrics.into_iter().zip(NAMES) {
                columns.push(Column {
                    name,
                    visits: budget,
                    scores,
                });
            }
        }
        Ok(Self {
            columns,
            rows,
            changes,
        })
    }

    fn calibrate(&self) -> Result<Vec<(u32, [usize; 3])>> {
        // Select on actual game outcome. A win instead of a loss counts
        // twice as much as a draw instead of a loss.
        let candidates = self
            .columns
            .iter()
            .enumerate()
            .filter_map(|(i, c)| matches!(c.name, "direct" | "played" | "keep-prior").then_some(i))
            .collect::<Vec<_>>();
        let gate = arbolearn_validation::PairedGate::new(-1.0..=1., 0.05)?;
        let score = |&i: &usize, row: &Vec<i32>| {
            row.get(i)
                .copied()
                .map(f64::from)
                .ok_or("incomplete outcome row")
        };
        let race = gate.race_on(candidates.iter().copied(), &self.rows, score)?;
        let costs = candidates
            .iter()
            .map(|&i| {
                self.columns
                    .get(i)
                    .map(|c| c.visits)
                    .ok_or("missing controller")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut panel = gate.budget_panel(&costs)?;
        let mut values = vec![0.; candidates.len()];
        for row in &self.rows {
            for (value, idx) in values.iter_mut().zip(&candidates) {
                *value = score(idx, row)?;
            }
            panel.observe(&values)?;
        }
        let screen = panel.baseline().screen()?;
        let mut choices = panel.choices()?.into_iter();
        let fallback = choices.next().ok_or("missing direct fallback")?;
        if fallback.ceiling != 0 || fallback.index != 0 {
            return Err("expected the direct policy at zero visits".into());
        }
        let lookup = |winner: usize| candidates.get(winner).copied().ok_or("unknown incumbent");
        let mut selected = Vec::new();
        let winners = race.incumbents().zip(screen.incumbents());
        for (&i, (upgrade, fixed)) in candidates.iter().zip(winners) {
            let col = self.columns.get(i).ok_or("missing controller")?;
            if col.name == "keep-prior" {
                let choice = choices.next().ok_or("missing budget")?;
                if choice.ceiling != col.visits {
                    return Err("mismatched budget".into());
                }
                selected.push((
                    col.visits,
                    [lookup(upgrade)?, lookup(fixed)?, lookup(choice.index)?],
                ));
            }
        }
        Ok(selected)
    }
}

pub(in super::super) fn compare(
    agent: &Agent,
    cases: &[Case],
    budgets: &[u32],
    calibration: Option<&[Case]>,
    views: Views,
    errors: bool,
) -> Result<()> {
    let network = super::super::distill::frozen(agent)?;
    let chosen = if let Some(rows) = calibration {
        Panel::measure(&network, rows, budgets, true, views)?.calibrate()?
    } else {
        Vec::new()
    };
    // The list above is fixed before inspecting the test positions.
    let test = Panel::measure(
        &network,
        cases,
        budgets,
        calibration.is_some() || errors,
        views,
    )?;
    if errors {
        // Grade the same prepared predictor that supplied the tree.
        // All choices are fixed before exposing any additional labels.
        training::report_errors(&network, cases, views)?;
    }
    for (budget, switches) in &test.changes {
        switches.report(*budget);
    }
    for col in &test.columns {
        col.scores.report(col.name, col.visits, cases.len());
    }
    for (cap, indices) in chosen {
        for (method, index) in ["race", "screen", "previous"].into_iter().zip(indices) {
            let selected = test.columns.get(index).ok_or("missing test controller")?;
            println!(
                "ceiling={cap} gate={method} selected={} visits={} optimal={}/{} regret_sum={}",
                selected.name,
                selected.visits,
                selected.scores.hits,
                cases.len(),
                selected.scores.regret
            );
        }
    }
    Ok(())
}

#[test]
fn calibration_carries_forward_the_best_supported_lower_budget() -> Result<()> {
    let columns = [
        ("direct", 0),
        ("played", 8),
        ("keep-prior", 8),
        ("played", 32),
        ("keep-prior", 32),
    ]
    .into_iter()
    .map(|(name, visits)| Column {
        name,
        visits,
        scores: Scores::default(),
    })
    .collect();
    let mut panel = Panel {
        changes: Vec::new(),
        columns,
        rows: vec![vec![-1, 1, 0, 0, 1]; 128],
    };
    assert_eq!(panel.calibrate()?, [(8, [1; 3]), (32, [1; 3])]);
    panel.rows.fill(vec![0, -1, 0, 0, 1]);
    assert_eq!(panel.calibrate()?, [(8, [0; 3]), (32, [4; 3])]);
    // The expensive move beats direct by a wide margin but recovers
    // just one more draw than the cheaper incumbent.
    panel.rows.fill(vec![-1, 0, -1, -1, 0]);
    *panel.rows.last_mut().ok_or("missing row")? = vec![-1, -1, -1, -1, 0];
    let [_, (ceiling, [_, fixed, previous])]: [_; 2] =
        panel.calibrate()?.try_into().map_err(|_| "missing cap")?;
    assert_eq!((ceiling, fixed, previous), (32, 4, 1));
    Ok(())
}
