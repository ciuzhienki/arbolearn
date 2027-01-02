//! Compare search packets on a single learned stochastic graph, then deploy each frozen action table.
use super::{
    Discrete, Empirical, Env, Error, FiniteModel, Frame, GAMMA, Measured, Planner, Result, Row,
    STARTS,
    budget::{self, K},
    prepared,
};
use arbolearn::{
    model::ModelOutcome,
    rl::planning::InferenceCounts,
    search::{Spill, StopReason},
};

pub(super) mod readout;
pub(super) mod validation;

pub(super) const HEADER: &str = "task,block,view,cap,packet,initial_rows,initial_batches,recurrent_rows,recurrent_batches,predictions,visits,actions,ties,gaps,frequency,occupancy,resets,returns,steps";
const VISITS: usize = 128;

struct Root {
    predictions: usize,
    visits: u64,
    action: usize,
    tied: bool,
}

fn read(tree: ModelOutcome<'_, usize, f64>, cap: Option<u32>) -> Result<Root> {
    let (visits, added) = tree.visits();
    // Fresh latent trees do not merge equivalent states. A chance afterstate and its outcome each require a prediction.
    let predictions = tree.node_count().checked_sub(1).ok_or("no root")?;
    if visits != added
        || predictions as u64 > visits
        || cap.is_some_and(|n| tree.node_count() > n as usize)
    {
        return Err("inconsistent visits or predictions".into());
    }
    match tree.stop_reason() {
        Some(StopReason::Budget) if visits == VISITS as u64 => {}
        Some(StopReason::NodeLimit)
            if cap == Some(tree.node_count() as u32) && visits < VISITS as u64 => {}
        _ => return Err("unexpected search stop".into()),
    }
    let best = tree
        .allowed_edges()
        .map(|e| e.visits)
        .max()
        .ok_or("empty root")?;
    Ok(Root {
        predictions,
        visits,
        action: tree.played_action().ok_or("no recommendation")?,
        tied: tree.allowed_edges().filter(|e| e.visits == best).count() > 1,
    })
}

fn batch(
    planner: &mut Planner<Measured<FiniteModel>, usize>,
    roots: &[Discrete<usize, usize>],
    seed: u64,
    cap: Option<u32>,
    packet: u32,
) -> Result<(Vec<Root>, InferenceCounts)> {
    inspect(planner, roots, seed, cap, packet, |_, _| Ok(()))
}

fn inspect(
    planner: &mut Planner<Measured<FiniteModel>, usize>,
    roots: &[Discrete<usize, usize>],
    seed: u64,
    cap: Option<u32>,
    packet: u32,
    mut observe: impl FnMut(ModelOutcome<'_, usize, f64>, &Root) -> Result<()>,
) -> Result<(Vec<Root>, InferenceCounts)> {
    planner.packet = packet;
    planner.config.node_limit = cap;
    planner.config.spill = Spill::Root;
    let inputs = roots.iter().map(|o| (seed + 10 + o.state as u64, o));
    let rows = planner
        .recurrent()
        .inspect(inputs, |_, tree| {
            let root = read(tree, cap)?;
            observe(tree, &root)?;
            Ok(root)
        })?
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let calls = planner.evaluator.take_counts();
    if rows.len() != K
        || calls.initial_rows != K
        || calls.initial_batches != 1
        || calls.recurrent_rows != rows.iter().map(|r| r.predictions).sum::<usize>()
    {
        return Err("model counts disagree with the searched trees".into());
    }
    Ok((rows, calls))
}

fn column(values: impl IntoIterator<Item = impl std::fmt::Display>) -> String {
    values
        .into_iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

pub(super) fn run(
    label: &str,
    seed: u64,
    env: impl Env<Observation = Frame, Action = usize, Reward = f64, Error = Error> + Clone,
    limit: usize,
    data: &Empirical,
    diagnostic: &[Row],
    id: impl Fn(Frame) -> Result<usize>,
) -> Result<()> {
    let graph = data.snapshot(0)?;
    let roots = budget::roots(&graph)?;
    let mut planner = prepared(&graph, VISITS)?;
    let mut frequency = [0usize; K];
    for row in diagnostic {
        *frequency
            .get_mut(id(row.observation)?)
            .ok_or("bad cluster")? += 1;
    }

    // The converged values score the final decisions. Only the three warm sweeps enter the planner.
    let solved = graph.value_iteration(GAMMA, 1e-9, 1024)?;
    if solved.residual > 1e-9 {
        return Err("model did not converge".into());
    }
    let gap = |s, a| -> Result<f64> {
        let q = |a| graph.action_value(s, a, GAMMA, &solved.values);
        Ok(q(budget::action(&solved.actions, s)?)? - q(a)?)
    };
    let mut resets = None;
    for cap in [None, Some(33)] {
        for packet in [1, 2, 4] {
            let (rows, calls) = batch(&mut planner, &roots, seed, cap, packet)?;
            let actions: Vec<_> = rows.iter().map(|r| Some(r.action)).chain([None]).collect();
            let (report, starts, counts) = budget::deploy(env.clone(), seed, limit, &actions, &id)?;
            if resets.get_or_insert_with(|| starts.clone()) != &starts
                || report.episodes().len() != STARTS
            {
                return Err("unpaired episode starts".into());
            }
            let gaps = rows
                .iter()
                .enumerate()
                .map(|(s, r)| gap(s, r.action))
                .collect::<Result<Vec<_>>>()?;
            // Seven columns use cluster order. The final three keep paired start order, including every loss.
            let columns = [
                column(rows.iter().map(|r| r.predictions)),
                column(rows.iter().map(|r| r.visits)),
                column(rows.iter().map(|r| r.action)),
                column(rows.iter().map(|r| u8::from(r.tied))),
                column(gaps),
                column(frequency),
                column(counts),
                column(starts),
                column(report.episodes().iter().map(|e| e.reward)),
                column(report.episodes().iter().map(|e| e.steps)),
            ];
            println!(
                "{label},{},{packet},{},{},{},{},{}",
                cap.unwrap_or(0),
                calls.initial_rows,
                calls.initial_batches,
                calls.recurrent_rows,
                calls.recurrent_batches,
                columns.join(","),
            );
        }
    }
    Ok(())
}

#[test]
fn cached_terminals_and_stochastic_cycles_charge_distinct_work() -> Result<()> {
    use super::Mdp;
    use arbolearn::rl::mdp::Branch;

    let terminal = vec![Branch::new(1., K, 1.)];
    let mut states = vec![
        vec![terminal.clone(), vec![]],
        vec![terminal.clone(), terminal],
    ];
    for s in 2..K {
        let next = if s + 1 == K { 2 } else { s + 1 };
        states.push(vec![
            vec![Branch::new(0.5, s, 1.), Branch::new(0.5, next, 0.)],
            vec![Branch::new(1., s, 0.5)],
        ]);
    }
    states.push(vec![vec![], vec![]]);
    let graph = Mdp::new(0, states)?;
    let roots = budget::roots(&graph)?;
    let mut planner = prepared(&graph, VISITS)?;
    for cap in [None, Some(33)] {
        for packet in [1, 2, 4] {
            let (rows, calls) = batch(&mut planner, &roots, 53, cap, packet)?;
            let [single, tie, cycles @ ..] = rows.as_slice() else {
                return Err("missing controls".into());
            };
            assert_eq!(
                (single.predictions, single.visits, single.tied),
                (1, 128, false)
            );
            assert_eq!((tie.predictions, tie.visits, tie.tied), (2, 128, true));
            let expected = if cap.is_some() { 32 } else { VISITS };
            assert!(
                cycles
                    .iter()
                    .all(|r| r.visits == expected as u64 && r.predictions == expected)
            );
            assert_eq!(calls.recurrent_rows, 3 + cycles.len() * expected);
            assert!(calls.recurrent_batches > 0);
        }
    }
    Ok(())
}
