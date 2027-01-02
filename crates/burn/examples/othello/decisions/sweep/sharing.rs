//! Hold the proof rules and terminal convention fixed. Vary only whether
//! repeated positions share a node and how many visits they can absorb.
use super::*;
use arbolearn::search::StopReason;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Sharing {
    Tree,
    Graph(Option<u32>),
}

impl Sharing {
    fn parse(s: &str) -> Result<Vec<Self>> {
        let mut runs = Vec::new();
        for entry in s.split(',') {
            let rule = match entry {
                "tree" => Self::Tree,
                "full" => Self::Graph(None),
                cap => Self::Graph(Some(cap.parse()?)),
            };
            if runs.contains(&rule) {
                return Err("duplicate sharing rule".into());
            }
            runs.push(rule);
        }
        Ok(runs)
    }

    fn name(self) -> String {
        match self {
            Self::Tree => "tree".into(),
            Self::Graph(None) => "full".into(),
            Self::Graph(Some(n)) => n.to_string(),
        }
    }

    fn settings(self) -> (Mode, Option<u32>) {
        match self {
            Self::Tree => (Mode::Tree, None),
            Self::Graph(cap) => (Mode::Graph, cap),
        }
    }
}

#[derive(Default, PartialEq)]
struct Report {
    actions: Vec<Move>,
    visits: u64,
    certified: usize,
    nodes: usize,
    rows: usize,
    calls: usize,
}

struct Trial {
    rule: Sharing,
    report: Report,
    times: Vec<f64>,
    previous: Vec<i32>,
}

impl Trial {
    fn measure<M>(
        &mut self,
        network: &Prediction<M, Planes>,
        positions: &[Position<Board>],
        views: Views,
        budget: u32,
        batch: usize,
    ) -> Result<()> {
        let mut report = Report::default();
        let (mode, cap) = self.rule.settings();
        let start = Instant::now();
        for (index, chunk) in positions.chunks(batch).enumerate() {
            let mut plan = planner(Model::new(network).with_views(views), mode, budget);
            plan.config.catch_up_limit = cap;
            let inputs = chunk
                .iter()
                .enumerate()
                .map(|(i, p)| ((index * batch + i) as u64, p));
            let moves = plan.inspect(inputs, |_, out| -> Result<Move> {
                let added = out.visits().1;
                let solved = out.stop_reason() == Some(StopReason::Solved);
                if added > u64::from(budget) || (!solved && added != u64::from(budget)) {
                    return Err("unexpected end of sharing search".into());
                }
                report.certified += usize::from(solved);
                report.visits += added;
                report.nodes += out.node_count();
                out.played_action().ok_or_else(|| "missing move".into())
            })?;
            for action in moves {
                report.actions.push(action?);
            }
            report.rows += plan.evaluator.rows;
            report.calls += plan.evaluator.calls;
        }
        let ms = start.elapsed().as_secs_f64() * 1000.;
        if self.report.actions.is_empty() {
            self.report = report;
        } else if self.report != report {
            return Err("identical sharing trials changed decisions or work".into());
        } else {
            self.times.push(ms);
        }
        Ok(())
    }

    fn finish(&mut self, cases: &[Case], batch: usize, budget: u32) -> Result<()> {
        let r = std::mem::take(&mut self.report);
        let losses = distill::regrets(cases, &r.actions)?;
        let paired = losses.iter().zip(&self.previous);
        let up = paired.clone().filter(|&(a, b)| *a == 0 && *b != 0).count();
        let down = paired.filter(|&(a, b)| *a != 0 && *b == 0).count();
        self.times.sort_by(f64::total_cmp);
        println!(
            "sharing={} batch={batch} budget={budget} optimal={}/{} regret_sum={} recovered={up} dropped={down} certified={} visits={} nodes={} rows={} calls={} samples={} panel_ms={:.3}",
            self.rule.name(),
            losses.iter().filter(|&&v| v == 0).count(),
            cases.len(),
            losses.iter().sum::<i32>(),
            r.certified,
            r.visits,
            r.nodes,
            r.rows,
            r.calls,
            self.times.len(),
            median(&self.times)?,
        );
        self.previous = losses;
        self.times.clear();
        Ok(())
    }
}

pub(super) fn compare(
    agent: &Agent,
    test: &[Case],
    views: Views,
    limits: &str,
    args: &[String],
) -> Result<()> {
    if args
        .iter()
        .any(|s| matches!(s.as_str(), "--depths" | "--deep-budget"))
    {
        return Err("sharing sweeps use complete game states".into());
    }
    let grid = Grid::parse(args, test.len(), views)?;
    let rules = Sharing::parse(limits)?;
    let network = distill::frozen(agent)?;
    let baseline = distill::regrets(test, &direct_views(&network, test, views)?)?;
    let trees = positions(Mode::Tree, test);
    let graphs = positions(Mode::Graph, test);
    for batch in grid.batches {
        let mut trials = rules
            .iter()
            .map(|&rule| Trial {
                rule,
                report: Report::default(),
                times: Vec::new(),
                previous: baseline.clone(),
            })
            .collect::<Vec<_>>();
        for &budget in &grid.budgets {
            // Warm once, then rotate the first trial on each timed pass.
            for i in 0..=grid.repeat {
                let offset = i % trials.len();
                trials.rotate_left(offset);
                for trial in &mut trials {
                    let roots = if trial.rule == Sharing::Tree {
                        &trees
                    } else {
                        &graphs
                    };
                    trial.measure(&network, roots, views, budget, batch)?;
                }
                trials.rotate_right(offset);
            }
            for trial in &mut trials {
                trial.finish(test, batch, budget)?;
            }
        }
    }
    Ok(())
}

#[test]
fn measured_sharing_runs_can_reuse_a_network() -> Result<()> {
    for bad in ["", "1,", "0,-1", "0,00", "tree,tree", "all"] {
        assert!(Sharing::parse(bad).is_err());
    }
    let test = dataset(8, 2718)?;
    let device = default_device();
    let model = ResidualNet::new(config(4, 0), &device, 2026)?;
    let agent = PolicyValue::for_mover(model, Planes, &device, 0.002)?;
    let args = [
        "--sharing",
        "tree,full,0,1",
        "--budgets",
        "8,16",
        "--repeat",
        "1",
        "--batches",
        "4",
    ]
    .map(str::to_string);
    sweep(&agent, &test, &args, None, Views::default())?;
    Ok(())
}
