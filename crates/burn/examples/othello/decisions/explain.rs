//! Inspect every budget regression under the Gumbel rules of --benchmark-search.

use super::*;
use arbolearn::driver::lockstep_until;
use arbolearn::root::{Rule, Selection};
use arbolearn::search::{Outcome, Search, ValueBreakdown};
use std::collections::HashMap;

#[path = "explain/attribute.rs"]
mod attribute;
pub(super) use attribute::attribute;
#[path = "explain/frontier.rs"]
mod frontier;
#[path = "explain/readouts.rs"]
mod readouts;
pub(super) use readouts::{compare, ranking::rank};

#[derive(Default)]
pub(super) struct Oracle(HashMap<Othello, ZeroSum>, solver::Solver);

impl Oracle {
    pub(super) fn solve(&mut self, board: &Board) -> Option<ZeroSum> {
        if let Some(&v) = self.0.get(&board.0) {
            return Some(v);
        }
        let v = if let Some(v) = board.outcome() {
            v
        } else {
            let best = self.1.value(&board.0);
            ZeroSum(f64::from(if board.to_move() == 0 { best } else { -best }))
        };
        self.0.insert(board.0, v);
        Some(v)
    }

    fn breakdown(
        &mut self,
        tree: &Search<Board>,
        case: &Case,
        action: Move,
    ) -> Result<ValueBreakdown> {
        let mover = case.root.state.to_move();
        let q = tree
            .outcome()
            .value_breakdown(action, mover, |board| Some(self.solve(board)?.of(mover)))
            .ok_or("incomplete Gumbel subtree")?;
        if f64::from(score_for(case, action)?) != q.reference
            || q.residual().abs() > 1e-11
            || q.boundary != 0.
            || q.chance != 0.
            || q.decisions.get(mover as usize).is_none_or(|x| *x > 1e-12)
            || q.decisions
                .get((1 - mover) as usize)
                .is_none_or(|x| *x < -1e-12)
        {
            return Err(format!("unexpected Q decomposition {q:?}").into());
        }
        Ok(q)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Priors {
    Learned,
    Flat,
    Root,
    Interior,
}

// The unbounded lockstep driver evaluates every fresh root in its first call.
// This separates prior effects on candidate selection from later allocation.
struct Control<'a, M> {
    model: Model<'a, M>,
    exact: Option<&'a mut Oracle>,
    priors: Priors,
}

pub(super) fn solved<'a, M>(
    network: &'a Prediction<M, Planes>,
    oracle: &'a mut Oracle,
) -> impl Evaluator<Board> + 'a {
    Control {
        model: Model::new(network),
        exact: Some(oracle),
        priors: Priors::Learned,
    }
}

impl<M> Evaluator<Board> for Control<'_, M> {
    fn evaluate(&mut self, batch: &[&Board], out: &mut Vec<Evaluated<Move, ZeroSum>>) {
        let root = self.model.calls == 0;
        let flat = match self.priors {
            Priors::Learned => false,
            Priors::Flat => true,
            Priors::Root => root,
            Priors::Interior => !root,
        };
        let start = out.len();
        self.model.evaluate(batch, out);
        for (state, prediction) in batch.iter().zip(out.iter_mut().skip(start)) {
            if let Some(oracle) = &mut self.exact {
                let Some(v) = oracle.solve(state) else {
                    out.truncate(start);
                    return;
                };
                prediction.value = v;
            }
            if flat {
                prediction.priors.fill(1.);
            }
        }
    }
}

struct Cut {
    quota: u32,
    keep: usize,
    ranked: Vec<(Move, f64, f64)>,
}

impl Cut {
    // The next routing call retires the losers. Inspect the drained root just before it.
    fn snapshot(root: Outcome<'_, Board>) -> Option<Self> {
        let phase = root.halving()?;
        let quota = phase.quota()?;
        let &(keep, _) = phase.schedule().get(phase.phase_index() + 1)?;
        if keep >= phase.survivor_count()
            || !phase.survivors().all(|a| {
                root.action_visits(a)
                    .is_some_and(|(_, n)| n == u64::from(quota))
            })
        {
            return None;
        }
        let node = root.root_node();
        let mover = match node.kind() {
            arbolearn::search::NodeKind::Decision(player) => player,
            _ => return None,
        };
        let ranked = root
            .survivor_scores()
            .into_iter()
            .map(|(action, score)| Some((action, node.edge(action)?.value()?.of(mover), score)))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            quota,
            keep,
            ranked,
        })
    }

    fn report(&self, control: &str, old: Move) {
        if let Some(position) = self.ranked.iter().position(|&(a, _, _)| a == old) {
            if position < self.keep {
                return;
            }
            print!(
                "  {control} cut after {} visits, keep {}/{}, actions with Q and score",
                self.quota,
                self.keep,
                self.ranked.len()
            );
            for &(a, q, s) in &self.ranked {
                print!(" {a}({q:+.5},{s:+.5})");
            }
            println!();
        }
    }
}

struct Audit {
    trees: Vec<Search<Board>>,
    cuts: Vec<Vec<Cut>>,
}

impl Audit {
    fn run(
        positions: &[Position<Board>],
        mut planner: Planner<impl Evaluator<Board>, Move>,
        record: bool,
    ) -> Result<Self> {
        let seeds = positions.iter().enumerate().map(|(i, x)| (i as u64, x));
        if !record {
            return Ok(Self {
                trees: planner.search_batch(seeds)?,
                cuts: vec![],
            });
        }
        Self::record(planner, seeds)
    }

    fn record<'a>(
        mut planner: Planner<impl Evaluator<Board>, Move>,
        seeds: impl IntoIterator<Item = (u64, &'a Position<Board>)>,
    ) -> Result<Self> {
        let mut trees = planner.start_batch(seeds)?;
        let mut cuts: Vec<_> = (0..trees.len()).map(|_| vec![]).collect();
        lockstep_until(
            &mut trees,
            &mut planner.evaluator,
            1,
            usize::MAX,
            |i, root| {
                if let Some(cut) = Cut::snapshot(root)
                    && let Some(history) = cuts.get_mut(i)
                {
                    history.push(cut);
                }
                false
            },
        )?;
        Ok(Self { trees, cuts })
    }

    fn tree(&self, i: usize) -> Result<&Search<Board>> {
        self.trees
            .get(i)
            .ok_or_else(|| "missing search result".into())
    }

    fn report(&self, i: usize, control: &str, old: Move) {
        if let Some(tree) = self.trees.get(i) {
            print!("  {control} final action and score");
            for (a, s) in tree.outcome().survivor_scores() {
                print!(" {a} {s:+.5}");
            }
            println!();
        }
        if let Some(history) = self.cuts.get(i) {
            for cut in history {
                cut.report(control, old);
            }
        }
    }
}

struct Edge {
    action: Move,
    visits: u32,
    prior: f64,
    q: ValueBreakdown,
}

impl Edge {
    fn report(&self, mover: u8, budget: u32) {
        let q = &self.q;
        println!(
            "  n={budget} move={} visits={} prior={:.5} Q={:+.5} exact={:+.0} prediction={:+.5} own={:+.5} opponent={:+.5}",
            self.action,
            self.visits,
            self.prior,
            q.estimate,
            q.reference,
            q.prediction,
            q.decisions.get(mover as usize).copied().unwrap_or_default(),
            q.decisions
                .get((1 - mover) as usize)
                .copied()
                .unwrap_or_default(),
        );
    }
}

struct Row {
    budget: u32,
    choice: Move,
    edges: Vec<Edge>,
}

impl Row {
    fn edge(&self, action: Move) -> Option<&Edge> {
        self.edges.iter().find(|e| e.action == action)
    }

    fn chosen(&self) -> Result<&Edge> {
        self.edge(self.choice)
            .ok_or_else(|| "unvisited recommendation".into())
    }

    fn measure(
        tree: &Search<Board>,
        case: &Case,
        budget: u32,
        oracle: &mut Oracle,
    ) -> Result<Self> {
        let root = tree.outcome();
        let mut edges = Vec::new();
        for edge in root.actions().into_iter().filter(|e| e.visits != 0) {
            let q = oracle.breakdown(tree, case, edge.action)?;
            edges.push(Edge {
                action: edge.action,
                prior: edge.prior,
                visits: edge.visits,
                q,
            });
        }
        Ok(Self {
            budget,
            choice: root.played_action().ok_or("no recommendation")?,
            edges,
        })
    }
}

fn score_of(case: &Case, tree: &Search<Board>) -> Result<i32> {
    let choice = tree.outcome().played_action().ok_or("no recommendation")?;
    score_for(case, choice)
}

fn score_for(case: &Case, choice: Move) -> Result<i32> {
    case.outcomes
        .iter()
        .find_map(|&(a, v)| (a == choice).then_some(v))
        .ok_or_else(|| "invalid counterfactual move".into())
}

fn inspect<M>(
    network: &Prediction<M, Planes>,
    cases: &[Case],
    details: bool,
    mode: Mode,
    mut oracle: Oracle,
) -> Result<()> {
    let positions = positions(mode, cases);
    let mut previous: Vec<Row> = vec![];
    let mut frontier = frontier::Check::default();
    for budget in [8, 32, 128] {
        let run = |exact: Option<&mut Oracle>, priors| {
            let record = details
                && (priors == Priors::Learned || (priors == Priors::Flat && exact.is_some()));
            let model = Control {
                model: Model::new(network),
                exact,
                priors,
            };
            Audit::run(&positions, planner(model, mode, budget), record)
        };
        let base = run(None, Priors::Learned)?;
        let uniform = run(None, Priors::Flat)?;
        let exact = run(Some(&mut oracle), Priors::Learned)?;
        let both = run(Some(&mut oracle), Priors::Flat)?;
        if details {
            frontier.run(budget, cases, &base, &exact, &both, &mut oracle)?;
        }
        // Keep only the results of each additional control.
        let outcomes = |audit: Audit| -> Result<Vec<i32>> {
            cases
                .iter()
                .enumerate()
                .map(|(i, c)| score_of(c, audit.tree(i)?))
                .collect()
        };
        let comparisons = [
            ("root", outcomes(run(None, Priors::Root)?)?),
            ("inner", outcomes(run(None, Priors::Interior)?)?),
            (
                "exact_root",
                outcomes(run(Some(&mut oracle), Priors::Root)?)?,
            ),
            (
                "exact_inner",
                outcomes(run(Some(&mut oracle), Priors::Interior)?)?,
            ),
        ];
        let mut current = vec![];
        let (mut better, mut worse, mut checked) = (0, 0, 0);
        let (mut original_hits, mut uniform_hits, mut exact_hits, mut both_hits) = (0, 0, 0, 0);
        let (mut greedy_hits, mut mode_hits, mut minimax_hits, mut regret) = (0, 0, 0, 0);
        for (i, case) in cases.iter().enumerate() {
            let tree = base.tree(i)?;
            let row = Row::measure(tree, case, budget, &mut oracle)?;
            let action = row.chosen()?;
            checked += row.edges.len();
            let score = score_of(case, tree)?;
            let flat = score_of(case, uniform.tree(i)?)?;
            let solved = score_of(case, exact.tree(i)?)?;
            let ideal = score_of(case, both.tree(i)?)?;
            let choose = |labels: TrainingTargets<Move, ZeroSum>| {
                let a = labels
                    .select(Selection::Mode, &mut Rng::new(0))
                    .ok_or("empty policy")?;
                score_for(case, *a)
            };
            let greedy = choose(tree.outcome().targets_with(Rule::GREEDY)?)?;
            let best_mode = choose(tree.outcome().training_targets())?;
            let revised = tree.outcome().revalue(Rule::GREEDY)?;
            let minimax = choose(Rule::GREEDY.targets(case.root.state.to_move(), revised)?)?;
            minimax_hits += usize::from(minimax == case.best);
            regret += case.best - score;
            greedy_hits += usize::from(greedy == case.best);
            mode_hits += usize::from(best_mode == case.best);
            both_hits += usize::from(ideal == case.best);
            original_hits += usize::from(score == case.best);
            uniform_hits += usize::from(flat == case.best);
            exact_hits += usize::from(solved == case.best);
            if let Some(before) = previous.get(i) {
                let old = before.chosen()?;
                better += usize::from(action.q.reference > old.q.reference);
                worse += usize::from(action.q.reference < old.q.reference);
                if details && action.q.reference < old.q.reference {
                    println!(
                        "row={i} {}->{budget} solved outcome={:+.0}->{score:+} uniform={flat:+} exact_values={solved:+} both={ideal:+} greedy={greedy:+} mode={best_mode:+} minimax={minimax:+}",
                        before.budget, old.q.reference
                    );
                    for (name, values) in &comparisons {
                        print!("  {name}={:+}", values.get(i).ok_or("incomplete results")?);
                    }
                    println!();
                    base.report(i, "original", old.action);
                    if f64::from(solved) < old.q.reference {
                        exact.report(i, "exact", old.action);
                        let check = Row::measure(exact.tree(i)?, case, budget, &mut oracle)?;
                        for a in [old.action, check.choice] {
                            if let Some(edge) = check.edge(a) {
                                print!("  exact");
                                edge.report(case.root.state.to_move(), budget);
                            }
                        }
                    }
                    for report in [before, &row] {
                        for a in [old.action, action.action] {
                            if let Some(e) = report.edge(a) {
                                e.report(case.root.state.to_move(), report.budget);
                            }
                        }
                    }
                }
            }
            current.push(row);
        }
        print!(
            "budget={budget} checked={checked} optimal={original_hits}/{} uniform={uniform_hits} exact_values={exact_hits} both={both_hits} greedy={greedy_hits} mode={mode_hits} minimax={minimax_hits} regret={regret} better={better} worse={worse}",
            cases.len()
        );
        for (name, values) in comparisons {
            let hits = values
                .iter()
                .zip(cases)
                .filter(|(r, c)| **r == c.best)
                .count();
            print!(" {name}={hits}");
        }
        println!();
        previous = current;
    }
    Ok(())
}

pub(crate) fn explain(agent: &Agent, cases: &[Case], details: bool) -> Result<()> {
    let network = agent.evaluator();
    #[cfg(feature = "cpu-fast")]
    let network = network.prepare_cpu()?;
    #[cfg(all(not(feature = "cpu-fast"), feature = "cuda-fast"))]
    let network = network.prepare_cuda(0)?;
    inspect(&network, cases, details, Mode::Gumbel, Oracle::default())
}

/// Check every test label independently before using the solved child values to explain Q.
pub(in super::super) fn audit_training(agent: &Agent, cases: &[Case]) -> Result<()> {
    let mut oracle = Oracle::default();
    for (index, c) in cases.iter().enumerate() {
        let root = c.root.state;
        if oracle.1.values(&root) != c.outcomes {
            return Err(format!("incorrect test labels for position {index}").into());
        }
        oracle
            .0
            .insert(root, c.target.info.value.ok_or("missing value")?);
        for i in 0..c.outcomes.len() {
            let (child, value) = c.child(i)?;
            oracle.0.insert(child, value);
        }
    }
    println!(
        "verified_labels={} oracle_states={}",
        cases.len(),
        oracle.0.len()
    );
    let network = super::distill::frozen(agent)?;
    inspect(&network, cases, true, Mode::Pgx, oracle)
}
