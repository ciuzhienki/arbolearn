//! Real recurrent f32 search. The callback receives original row identifiers,
//! even for a singleton in the second part of a split.
use super::{
    Predictor, Result,
    board::{Move, Othello, PASS},
    elapsed,
};
use arbolearn_device::{
    BatchedModel, Columns, Config, Expansion, Prediction, Root, RootPolicy, Rule, Transform,
    Transition, TransitionBatch,
};
use serde_json::{Value, json};
use std::{io::Write, num::NonZeroUsize, time::Instant};

const ACTIONS: usize = PASS as usize + 1;
const OUTPUT: usize = ACTIONS + 1;
const INPUT: usize = 128;
pub(super) const ROWS: usize = 33;

fn settings() -> Config {
    Config {
        budget: 128,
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

pub(super) fn root(line: &str) -> Result<Othello> {
    let parts = line.split_ascii_whitespace().collect::<Vec<_>>();
    let [own, opp, player, passes] = parts.as_slice() else {
        return Err("bad root format".into());
    };
    let b = Othello {
        own: own.parse()?,
        opp: opp.parse()?,
        to_move: player.parse()?,
        passes: passes.parse()?,
    };
    if terminal(b)
        || b.to_move > 1
        || b.passes != 0
        || b.own & b.opp != 0
        || (b.own | b.opp).count_zeros() != 6
        || b.move_mask().count_ones() < 2
    {
        return Err("invalid six-empty root".into());
    }
    Ok(b)
}

fn decode(
    b: Othello,
    rows: &mut std::slice::Iter<'_, [f32; OUTPUT]>,
) -> Result<Prediction<Othello>> {
    let mut mask = [false; ACTIONS];
    let (black, logits) = if terminal(b) {
        (f64::from(b.black_lead().signum()), vec![0.; ACTIONS])
    } else {
        let row = rows.next().ok_or("missing scores")?;
        let v = f64::from(row[ACTIONS]);
        if !(-1. ..=1.).contains(&v) || row.iter().any(|x| !x.is_finite()) {
            return Err("invalid prediction".into());
        }
        let mut legal = Vec::new();
        b.legal_moves(&mut legal);
        for a in legal {
            mask[usize::from(a)] = true;
        }
        (
            if b.to_move == 0 { v } else { -v },
            row[..ACTIONS].iter().copied().map(f64::from).collect(),
        )
    };
    Ok(Prediction::from_logits(
        b,
        usize::from(b.to_move),
        vec![black, -black],
        &mask,
        logits,
    )?)
}

// Original row, visit, move, oriented parent, turn/pass tag and terminal child.
type Event = (usize, u32, usize, u64, u64, u8, bool);
struct Call {
    trace: Vec<Event>,
    mode: &'static str,
    ns: u64,
    scores: Vec<f32>,
}

fn predict(p: &mut Predictor<'_>, boards: &[Othello], trace: Vec<Event>) -> Result<Call> {
    let mut x = Vec::with_capacity(boards.len() * INPUT);
    for &b in boards {
        if !terminal(b) {
            for i in 0..64 {
                x.push(((b.own >> i) & 1) as f32);
                x.push(((b.opp >> i) & 1) as f32);
            }
        }
    }
    let start = Instant::now();
    let (mode, scores, ns) = if x.is_empty() {
        ("skip", Vec::new(), 0)
    } else {
        let (mode, values) = p.predict(&x, trace.is_empty())?;
        (mode, values, elapsed(start)?)
    };
    if scores.len() != x.len() / INPUT * OUTPUT {
        return Err("wrong output length".into());
    }
    Ok(Call {
        trace,
        mode,
        ns,
        scores,
    })
}

pub(super) struct Delivery {
    columns: Columns,
    calls: Vec<Call>,
    root: u64,
    ready: u64,
}

pub(super) fn serve(
    predictor: &mut Predictor<'_>,
    boards: &[Othello],
    start: Instant,
) -> Result<Delivery> {
    let mut calls = Vec::with_capacity(257);
    let first = predict(predictor, boards, vec![])?;
    let mut rows = first.scores.as_chunks::<OUTPUT>().0.iter();
    let predictions = boards
        .iter()
        .map(|&b| decode(b, &mut rows))
        .collect::<Result<Vec<_>>>()?;
    calls.push(first);
    let root = elapsed(start)?;
    let mut model = BatchedModel::new(predictions)?.into_f32()?;
    if predictor.limited {
        model = model.with_batch_limit(NonZeroUsize::new(32).ok_or("limit")?);
    }
    let roots = (0..ROWS).map(Root::new).collect::<Vec<_>>();
    let ready = elapsed(start)?;
    let columns = model.search_columns(
        &roots,
        settings(),
        |requests: &[Expansion<'_, Othello>],
         replies: &mut TransitionBatch<Othello>|
         -> Result<()> {
            if requests.is_empty() {
                return Err("empty callback".into());
            }
            let mut children = Vec::with_capacity(requests.len());
            let mut trace = Vec::with_capacity(requests.len());
            for r in requests {
                let b = *r.state;
                let mut child = b;
                child.play(Move::try_from(r.action)?);
                trace.push((
                    r.row,
                    r.visit,
                    r.action,
                    b.own,
                    b.opp,
                    b.to_move + 2 * b.passes,
                    terminal(child),
                ));
                children.push(child);
            }
            let call = predict(predictor, &children, trace)?;
            let mut rows = call.scores.as_chunks::<OUTPUT>().0.iter();
            for b in children {
                replies.push(Transition {
                    child: decode(b, &mut rows)?,
                    reward: vec![0.; 2],
                    discount: 1.,
                });
            }
            calls.push(call);
            Ok(())
        },
    )?;
    if columns.players != 2 || columns.actions != ACTIONS {
        return Err("wrong column dimensions".into());
    }
    Ok(Delivery {
        columns,
        calls,
        root,
        ready,
    })
}

impl Delivery {
    pub(super) fn record(self, bytes: &mut Vec<u8>) -> Result<Value> {
        let mut calls = Vec::with_capacity(self.calls.len());
        for c in self.calls {
            let offset = bytes.len();
            for x in &c.scores {
                bytes.write_all(&x.to_le_bytes())?;
            }
            calls.push(json!({"events":c.trace,"mode":c.mode,"ns":c.ns,"rows":c.scores.len()/OUTPUT,"offset":offset,"bytes":bytes.len()-offset}));
        }
        let c = self.columns;
        let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
        Ok(json!({
            "root":self.root,"ready":self.ready,"calls":calls,
            "action":c.action,"visits":c.visits,"value":bits(c.value),
            "improved":bits(c.improved),"policy_value":bits(c.policy_value),"qvalues":bits(c.qvalues),
        }))
    }
}
