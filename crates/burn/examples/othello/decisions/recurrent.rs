//! Compare the direct game driver and the recurrent model on the same evaluator.

use super::*;
use arbolearn::rl::planning::GameModel;

struct Run<'a, M> {
    network: &'a Prediction<M, Planes>,
    positions: &'a [Position<Board>],
    budget: u32,
    packet: u32,
}

#[derive(Default)]
struct Samples {
    elapsed: Vec<f64>,
    evaluator: Vec<f64>,
    work: Option<(usize, usize)>,
}

impl Samples {
    fn record<M>(&mut self, start: Instant, model: &Model<'_, M>) -> Result<()> {
        self.elapsed.push(start.elapsed().as_secs_f64() * 1000.);
        self.evaluator.push(model.elapsed.as_secs_f64() * 1000.);
        let pair = (model.calls, model.rows);
        if self.work.replace(pair).is_some_and(|prev| prev != pair) {
            return Err("repeated run changed the evaluator workload".into());
        }
        Ok(())
    }
    fn report(&mut self, name: &str, budget: u32, packet: u32) -> Result<()> {
        let (calls, rows) = self.work.ok_or("missing work")?;
        println!(
            "{name} budget={budget} packet={packet} calls={calls} rows={rows} median_ms={:.4} evaluator_ms={:.4}",
            median(&mut self.elapsed)?,
            median(&mut self.evaluator)?
        );
        Ok(())
    }
}

fn median(xs: &mut [f64]) -> Result<f64> {
    xs.sort_by(f64::total_cmp);
    xs.get(xs.len() / 2)
        .copied()
        .ok_or_else(|| "empty times".into())
}

impl<M> Run<'_, M> {
    fn batch(&self) -> impl Iterator<Item = (u64, &Position<Board>)> {
        self.positions
            .iter()
            .enumerate()
            .map(|(i, s)| (i as u64, s))
    }
    fn plan<E>(&self, evaluator: E) -> Planner<E, Move> {
        let mut plan = planner(evaluator, Mode::Pgx, self.budget);
        plan.config.afterstates = true;
        plan.config.limit_new_terminals = true;
        plan.packet = self.packet;
        plan
    }

    fn verify(&self, cases: &[Case]) -> Result<Vec<SearchDecision<Board>>> {
        let mut direct = self.plan(Model::new(self.network));
        let mut model = self.plan(GameModel::new(Model::new(self.network)));
        let expected = direct.inspect(self.batch(), |_, out| {
            (out.actions(), out.played_action(), out.training_targets())
        })?;
        if self.packet > 1 {
            // Change only the information available on a newly terminal edge.
            direct.config.limit_new_terminals = false;
            let immediate = direct.inspect(self.batch(), |_, out| {
                (out.actions(), out.played_action(), out.training_targets())
            })?;
            let changed = immediate
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a != b)
                .count();
            let moves = immediate
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.1 != b.1)
                .count();
            let visits = immediate
                .iter()
                .zip(&expected)
                .filter(|(a, b)| {
                    a.0.iter()
                        .map(|x| x.visits)
                        .ne(b.0.iter().map(|x| x.visits))
                })
                .count();
            println!("terminal capacity changed roots={changed} visits={visits} moves={moves}");
            score(
                cases,
                immediate.into_iter().filter_map(|(_, a, _)| a),
                "game with immediate terminals",
            )?;
        }
        let actual = model.recurrent().inspect(self.batch(), |_, out| {
            (out.actions(), out.played_action(), out.training_targets())
        })?;
        if let Some((row, (a, b))) = expected
            .iter()
            .zip(&actual)
            .enumerate()
            .find(|(_, (a, b))| a != b)
        {
            return Err(format!(
                "different root at budget {} packet {} row {row}: {a:?} {b:?}",
                self.budget, self.packet
            )
            .into());
        }
        if actual.len() != self.positions.len() || expected.len() != actual.len() {
            return Err("missing root".into());
        }
        expected
            .into_iter()
            .map(|(_, action, info)| {
                Ok(Decision {
                    action: action.ok_or("missing action")?,
                    info,
                })
            })
            .collect::<Result<_>>()
    }

    fn compare(&self, cases: &[Case]) -> Result<()> {
        // Check every action statistic outside the measured region and warm both routes.
        let expected = self.verify(cases)?;
        score(
            cases,
            expected.iter().map(|d| d.action),
            &format!("both budget={} packet={}", self.budget, self.packet),
        )?;
        let mut game = Samples::default();
        let mut model = Samples::default();
        for round in 0..11 {
            for recurrent in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                let eval = Model::new(self.network);
                let decisions = if recurrent {
                    let mut plan = self.plan(GameModel::new(eval));
                    let d = reanalyze(&mut plan.recurrent(), self.batch())?;
                    model.record(start, &plan.evaluator.evaluator)?;
                    d
                } else {
                    let mut plan = self.plan(eval);
                    let d = reanalyze(&mut plan, self.batch())?;
                    game.record(start, &plan.evaluator)?;
                    d
                };
                if decisions != expected {
                    return Err("decision or training label changed".into());
                }
            }
        }
        if game.work != model.work {
            return Err("drivers submitted different evaluator workloads".into());
        }
        game.report("game", self.budget, self.packet)?;
        model.report("recurrent", self.budget, self.packet)?;
        Ok(())
    }
}

pub(in super::super) fn benchmark_recurrent<M>(
    network: &Prediction<M, Planes>,
    cases: &[Case],
) -> Result<()> {
    let positions = positions(Mode::Pgx, cases);
    for (budget, packet) in [(8, 1), (32, 1), (128, 1), (128, 4)] {
        Run {
            network,
            positions: &positions,
            budget,
            packet,
        }
        .compare(cases)?;
    }
    Ok(())
}

/// Replay the host protocol with a local evaluator. Every observation gets a full row in slot order, including illegal moves with zero visits.
pub(in super::super) fn trace(
    agent: &Agent,
    cases: &[Case],
    batch: usize,
    budget: u32,
    packet: u32,
    rows: usize,
) -> Result<Value> {
    if batch == 0 || budget == 0 || packet == 0 || rows == 0 || !cases.len().is_multiple_of(batch) {
        return Err("need positive sizes and a batch dividing the holdout".into());
    }
    let network = distill::frozen(agent)?;
    let roots = positions(Mode::Pgx, cases);
    let mut plan = planner(Model::new(&network), Mode::Pgx, budget)
        .with_batch_limit(rows)
        .map_evaluator(GameModel::new);
    plan.packet = packet;
    let mut moves = Vec::with_capacity(cases.len());
    let mut visits = Vec::with_capacity(cases.len());
    for group in roots.chunks(batch) {
        let inputs = group.iter().map(|state| (0, state));
        let decisions = plan.recurrent().inspect(inputs, |_, out| -> Result<_> {
            let action = out.played_action().ok_or("missing search decision")?;
            let mut counts = vec![0; SLOTS];
            for (a, n, _) in out.visit_counts() {
                *counts.get_mut(usize::from(a)).ok_or("invalid move")? = n;
            }
            if counts.iter().sum::<u64>() != u64::from(budget) {
                return Err("incomplete search".into());
            }
            Ok((action, counts))
        })?;
        for decision in decisions {
            let (action, counts) = decision?;
            moves.push(action);
            visits.push(counts);
        }
    }
    Ok(json!({"actions":moves, "visits":visits}))
}
