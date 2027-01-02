//! Four schedules for one frozen residual model and one f32 search configuration.

#[path = "../../../src/othello/bitboard.rs"]
mod bitboard;
#[allow(
    dead_code,
    clippy::new_without_default,
    clippy::manual_isolate_lowest_one
)]
#[path = "../../../src/othello/board.rs"]
mod board;
#[path = "../../../../../burn/examples/othello/training/resident/kernel.rs"]
mod kernel;
#[cfg(test)]
mod tests;
mod trace;

use arbolearn_burn::{CudaPredictor, CudaResidual, CudaResidualBatch, ResidualConfig};
use arbolearn_device::{
    BatchedModel, Columns, Config, Expansion, Prediction, Root, RootPolicy, Rule, Transform,
    Transition, TransitionBatch,
    cuda::{CudaBatchSearch, CudaMatrix},
};
use board::{Move, Othello, PASS};
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, Write},
    time::Instant,
};
use trace::Trace;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SLOTS: usize = PASS as usize + 1;
const INPUT: usize = 128;
const OUTPUT: usize = 66;
const DEV: usize = 256;
const SHAPES: [usize; 2] = [1, 32];

#[derive(Clone, Copy, Debug)]
struct Request<'a> {
    id: &'a str,
    mode: &'a str,
    budget: u32,
    start: usize,
    n: usize,
    audit: bool,
}

fn request(line: &str) -> Result<Request<'_>> {
    let parts = line.split_ascii_whitespace().collect::<Vec<_>>();
    let [id, mode, budget, start, n, audit] = parts.as_slice() else {
        return Err("expected ID MODE BUDGET START ROWS AUDIT".into());
    };
    let req = Request {
        id,
        mode,
        budget: budget.parse()?,
        start: start.parse()?,
        n: n.parse()?,
        audit: audit.parse()?,
    };
    if !matches!(req.mode, "host" | "eager" | "capture" | "queue")
        || !matches!(req.budget, 32 | 128)
        || !SHAPES.contains(&req.n)
        || !(DEV / 2..=DEV - req.n).contains(&req.start)
    {
        return Err("expected a registered mode, budget and dev-b slice".into());
    }
    Ok(req)
}

fn config(budget: u32) -> Config {
    Config {
        budget,
        root: Some(RootPolicy::Halving { candidates: 16 }),
        rule: Rule::Tracking,
        transform: Transform::Standardized,
        gumbel_scale: 0.,
        seed: 0,
        rollout_seed: 0,
        search_single_action: false,
        max_depth: None,
        trace_decay: 1.,
        root_scale_limit: None,
        reconsider: false,
    }
}

fn terminal(b: Othello) -> bool {
    b.is_over() || b.own == 0 || b.opp == 0 || (b.own | b.opp) == u64::MAX
}

fn state(b: Othello) -> [u64; 3] {
    [b.own, b.opp, u64::from(b.to_move) + 2 * u64::from(b.passes)]
}

fn position(line: &str) -> Result<Othello> {
    let parts = line.split_ascii_whitespace().collect::<Vec<_>>();
    let [own, opp, player, passes] = parts.as_slice() else {
        return Err("invalid board".into());
    };
    let b = Othello {
        own: own.parse()?,
        opp: opp.parse()?,
        to_move: player.parse()?,
        passes: passes.parse()?,
    };
    if terminal(b)
        || b.to_move > 1
        || b.own & b.opp != 0
        || (b.own | b.opp).count_zeros() != 14
        || b.move_mask().count_ones() < 2
    {
        return Err("expected a 14-empty development decision".into());
    }
    Ok(b)
}

fn encode(b: Othello, x: &mut [f32]) {
    for (i, pair) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        pair[0] = ((b.own >> i) & 1) as f32;
        pair[1] = ((b.opp >> i) & 1) as f32;
    }
}

fn decode(b: Othello, row: &[f32]) -> Result<Prediction<Othello>> {
    let mut legal = [false; SLOTS];
    let raw = f64::from(row[SLOTS]);
    if !(-1. ..=1.).contains(&raw) {
        return Err("invalid mover value".into());
    }
    let black = if terminal(b) {
        f64::from(b.black_lead().signum())
    } else {
        let mut moves = Vec::new();
        b.legal_moves(&mut moves);
        for a in moves {
            legal[usize::from(a)] = true;
        }
        if b.to_move == 0 { raw } else { -raw }
    };
    Ok(Prediction::from_logits(
        b,
        usize::from(b.to_move),
        vec![black, -black],
        &legal,
        row[..SLOTS].iter().copied().map(f64::from).collect(),
    )?)
}

fn initial(net: &CudaResidual, boards: &[Othello]) -> Result<Vec<Prediction<Othello>>> {
    let mut x = vec![0.; boards.len() * INPUT];
    for (&b, row) in boards.iter().zip(x.as_chunks_mut::<INPUT>().0) {
        encode(b, row);
    }
    let scores = net.predict(&x)?;
    if scores.len() != boards.len() * OUTPUT {
        return Err("missing root predictions".into());
    }
    boards
        .iter()
        .zip(scores.as_chunks::<OUTPUT>().0)
        .map(|(&b, row)| decode(b, row))
        .collect()
}

struct Plan<'a> {
    n: usize,
    eager: CudaResidualBatch<'a>,
    graph: CudaResidualBatch<'a>,
}

fn prepare(net: &CudaResidual, n: usize) -> Result<(Plan<'_>, Value)> {
    let start = Instant::now();
    // Warm the ordinary host-prediction shape separately from both resident grids.
    let zeros = vec![0.; n * INPUT];
    let warm = net.predict(&zeros)?;
    if warm.len() != n * OUTPUT {
        return Err("missing warm-up outputs".into());
    }
    let predict_ns = start.elapsed().as_nanos();
    let eager = net.prepare_resident(CudaMatrix::from_rows(INPUT, zeros.clone(), 0)?)?;
    let mut graph = net.prepare_resident(CudaMatrix::from_rows(INPUT, zeros, 0)?)?;
    let before = start.elapsed().as_nanos();
    graph.capture()?;
    let end = start.elapsed().as_nanos();
    let info = json!({
        "n":n, "predict_ns":predict_ns, "prepare_ns":before-predict_ns,
        "capture_ns":end-before, "inference_bytes":graph.workspace_bytes(),
        "eager_bytes":eager.workspace_bytes()
    });
    Ok((Plan { n, eager, graph }, info))
}

#[derive(Default)]
struct Work {
    waves: usize,
    physical: usize,
    host_tail_ns: u128,
    host_tail_waves: usize,
    tree_bytes: Option<usize>,
    workspace_bytes: Option<usize>,
}

impl Work {
    fn submitted(&mut self, n: usize) {
        self.waves += 1;
        self.physical += n;
    }

    // Device search submits the entire plan even when every row is inactive.
    // Measure only whole waves added after the host search has returned.
    fn finish_host(
        &mut self,
        n: usize,
        budget: u32,
        mut predict: impl FnMut(&[f32]) -> Result<Vec<f32>>,
    ) -> Result<()> {
        let target = 1 + budget as usize;
        if self.waves < target {
            let start = Instant::now();
            while self.waves < target {
                let scores = predict(&vec![0.; n * INPUT])?;
                if scores.len() != n * OUTPUT {
                    return Err("missing padded predictions".into());
                }
                self.submitted(n);
                self.host_tail_waves += 1;
            }
            self.host_tail_ns = start.elapsed().as_nanos();
        }
        Ok(())
    }
}

// Keep row identity even on waves with cached leaves. A terminal still consumes
// its row, with the exact terminal utility replacing the prediction on decode.
fn successors(n: usize, requests: &[Expansion<'_, Othello>]) -> Result<(Vec<Othello>, Vec<f32>)> {
    let mut children = Vec::with_capacity(requests.len());
    let mut x = vec![0.; n * INPUT];
    for r in requests {
        let mut b = *r.state;
        b.play(Move::try_from(r.action)?);
        encode(b, &mut x[INPUT * r.row..INPUT * (r.row + 1)]);
        children.push(b);
    }
    Ok((children, x))
}

fn host(
    net: &CudaResidual,
    model: &BatchedModel<Othello, f32>,
    roots: &[Root],
    config: Config,
    work: &mut Work,
    mut audit: Option<&mut Trace>,
) -> Result<Columns> {
    let n = roots.len();
    let result = model.search_columns(
        roots,
        config,
        |requests, out: &mut TransitionBatch<Othello>| -> Result<()> {
            let (children, x) = successors(n, requests)?;
            let scores = net.predict(&x)?;
            if scores.len() != n * OUTPUT {
                return Err("missing prediction rows".into());
            }
            if let Some(t) = &mut audit {
                t.host(work.waves - 1, requests, &children)?;
            }
            work.submitted(n);
            for (r, b) in requests.iter().zip(children) {
                out.push(Transition {
                    child: decode(b, &scores[r.row * OUTPUT..(r.row + 1) * OUTPUT])?,
                    reward: vec![0.; 2],
                    discount: 1.,
                });
            }
            Ok(())
        },
    )?;
    work.finish_host(n, config.budget, |x| Ok(net.predict(x)?))?;
    Ok(result)
}

fn resident(
    search: &mut CudaBatchSearch<'_, f32, u64>,
    model: &mut impl CudaPredictor,
    work: &mut Work,
    mut audit: Option<&mut Trace>,
) -> Result<Columns> {
    Ok(search.run_columns(|b| -> Result<()> {
        if let Some(t) = &mut audit {
            t.device(work.waves - 1, b, model)?;
        } else {
            kernel::apply(model, b)?;
        }
        work.submitted(b.action.shape().0);
        Ok(())
    })?)
}

struct Run {
    columns: Columns,
    work: Work,
    ns: u128,
    root_ns: u128,
    prepare_ns: u128,
}

fn run(
    net: &CudaResidual,
    plan: &mut Plan<'_>,
    req: Request<'_>,
    boards: &[Othello],
    audit: Option<&mut Trace>,
) -> Result<Run> {
    let mut work = Work::default();
    let now = Instant::now();
    let first = initial(net, boards)?;
    let root_ns = now.elapsed().as_nanos();
    work.submitted(boards.len());
    let config = config(req.budget);
    let roots = (0..boards.len()).map(Root::new).collect::<Vec<_>>();
    let (columns, prepared, ns) = if req.mode == "host" {
        let model = BatchedModel::new(first)?.into_f32()?;
        let ready = now.elapsed().as_nanos();
        let columns = host(net, &model, &roots, config, &mut work, audit)?;
        (columns, ready, now.elapsed().as_nanos())
    } else {
        let packed = first.into_iter().map(|p| p.map_state(state)).collect();
        let model = BatchedModel::new(packed)?.into_f32()?;
        let device = model.cuda_typed::<u64>(0)?;
        let mut search = device.prepare(&roots, config)?;
        if search.rounds() != req.budget as usize {
            return Err("unexpected resident plan length".into());
        }
        let ready = now.elapsed().as_nanos();
        let columns = match req.mode {
            "eager" => resident(&mut search, &mut plan.eager, &mut work, audit)?,
            "capture" => resident(&mut search, &mut plan.graph, &mut work, audit)?,
            "queue" => plan
                .graph
                .with_queue(|q| resident(&mut search, q, &mut work, audit))??,
            _ => return Err("unknown resident mode".into()),
        };
        let elapsed = now.elapsed().as_nanos();
        work.tree_bytes = Some(search.tree_bytes());
        work.workspace_bytes = Some(device.workspace_bytes(&roots, config)?);
        (columns, ready, elapsed)
    };
    if work.waves != 1 + req.budget as usize || work.physical != work.waves * boards.len() {
        return Err("prediction work changed".into());
    }
    Ok(Run {
        columns,
        work,
        ns,
        root_ns,
        prepare_ns: prepared - root_ns,
    })
}

fn check(columns: &Columns, boards: &[Othello], budget: u32) -> Result<()> {
    let n = boards.len();
    if columns.actions != SLOTS
        || columns.players != 2
        || columns.action.len() != n
        || columns.visits.len() != n * SLOTS
        || columns.improved.len() != n * SLOTS
        || columns.value.len() != 2 * n
        || columns.policy_value.len() != 2 * n
        || columns.qvalues.len() != 2 * n * SLOTS
        || !columns
            .value
            .iter()
            .chain(&columns.policy_value)
            .chain(&columns.qvalues)
            .all(|x| x.is_finite())
    {
        return Err("invalid result shape or scores".into());
    }
    for (i, b) in boards.iter().enumerate() {
        let range = i * SLOTS..(i + 1) * SLOTS;
        let visits = &columns.visits[range.clone()];
        let policy = &columns.improved[range];
        let mut moves = Vec::new();
        b.legal_moves(&mut moves);
        if !moves.contains(&Move::try_from(columns.action[i])?)
            || visits.iter().map(|&x| u64::from(x)).sum::<u64>() != u64::from(budget)
            || !policy.iter().all(|x| x.is_finite() && *x >= 0.)
            || (policy.iter().sum::<f64>() - 1.).abs() > 1e-4
            || (0..SLOTS)
                .any(|a| !moves.contains(&(a as Move)) && (visits[a] != 0 || policy[a] != 0.))
        {
            return Err("invalid root action, policy or counts".into());
        }
    }
    Ok(())
}

fn query(
    net: &CudaResidual,
    plan: &mut Plan<'_>,
    req: Request<'_>,
    boards: &[Othello],
) -> Result<Value> {
    let result = run(net, plan, req, boards, None)?;
    let c = result.columns;
    check(&c, boards, req.budget)?;
    let mut response = json!({
        "type":"R", "id":req.id, "mode":req.mode, "start":req.start,
        "n":req.n, "budget":req.budget, "audit":req.audit,
        "ns":result.ns, "root_ns":result.root_ns, "prepare_ns":result.prepare_ns,
        "host_tail_ns":result.work.host_tail_ns, "host_tail_waves":result.work.host_tail_waves,
        "waves":result.work.waves, "physical":result.work.physical,
        "tree_bytes":result.work.tree_bytes, "workspace_bytes":result.work.workspace_bytes,
        "action":c.action, "visits":c.visits, "value":c.value, "improved":c.improved,
        "policy_value":c.policy_value, "qvalues":c.qvalues,
        "trace":null, "logical":null, "terminal":null, "padding":null
    });
    if req.audit {
        let mut trace = Trace::new(req)?;
        let repeat = run(net, plan, req, boards, Some(&mut trace))?;
        if repeat.columns != c {
            return Err("trace changed result columns".into());
        }
        trace.report(boards, &mut response)?;
    }
    Ok(response)
}

fn main() -> Result<()> {
    let [_, math, weights, path]: [String; 4] = std::env::args()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "expected cuda|winograd WEIGHTS POSITIONS")?;
    let boards = std::fs::read_to_string(path)?
        .lines()
        .map(position)
        .collect::<Result<Vec<_>>>()?;
    let bytes = std::fs::read(weights)?;
    if boards.len() != DEV || bytes.len() != 1_675_776 {
        return Err("unexpected panel or weight length".into());
    }
    let weights = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect::<Vec<_>>();
    let load = match math.as_str() {
        "cuda" => CudaResidual::from_weights,
        "winograd" => CudaResidual::from_weights_winograd,
        _ => return Err("expected cuda or winograd".into()),
    };
    let cfg = ResidualConfig {
        image: [8, 8, 2],
        width: 64,
        blocks: 2,
        actions: SLOTS,
        values: 1,
    };
    let start = Instant::now();
    let net = load(cfg, &weights, 0)?;
    let load_ns = start.elapsed().as_nanos();
    let mut plans = Vec::new();
    let mut info = Vec::new();
    for n in SHAPES {
        let (plan, detail) = prepare(&net, n)?;
        plans.push(plan);
        info.push(detail);
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "{}",
        json!({
            "type":"READY", "math":math, "roots":boards.len(),
            "load_ns":load_ns, "setup_ns":start.elapsed().as_nanos(), "plans":info
        })
    )?;
    out.flush()?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let req = request(&line)?;
        let plan = plans
            .iter_mut()
            .find(|p| p.n == req.n)
            .ok_or("missing shape")?;
        let response = query(&net, plan, req, &boards[req.start..req.start + req.n])?;
        writeln!(out, "{response}")?;
        out.flush()?;
    }
    Ok(())
}
