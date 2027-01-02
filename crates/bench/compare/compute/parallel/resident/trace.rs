//! Record states and transition replies only in the independent verification pass.
#![allow(clippy::too_many_arguments)]

use super::{INPUT, OUTPUT, Othello, Request, Result, SLOTS, kernel, state, terminal};
use arbolearn_burn::{CudaPredictor, Error as ModelError};
use arbolearn_device::{
    Expansion,
    cuda::{CudaExpansion, CudaMatrix},
};
use cubecl::prelude::*;
use serde_json::{Value, json};
use std::collections::HashSet;

const WORDS: usize = 8;
// Mover value before decoding, actor, discount, two rewards, two values, and priors.
pub(super) const FIELDS: usize = 7 + SLOTS;
type Event = (u32, u8, u64, u64, u64, bool);

pub(super) enum Trace {
    Host {
        n: usize,
        words: Vec<u64>,
    },
    Device {
        n: usize,
        matrices: Box<(CudaMatrix<u64>, CudaMatrix<f64>)>,
    },
}

#[cube(launch)]
fn record_mover(wave: u32, scores: &[f32], replies: &mut [f64]) {
    let row = ABSOLUTE_POS;
    let n = scores.len() / 66;
    if row < n {
        replies[72 * ((wave as usize) * n + row)] = scores[66 * row + 65] as f64;
    }
}

// Tap just the mover value, preserving the production encoder, predictor and decoder.
struct Audited<'a, T> {
    model: &'a mut T,
    replies: &'a mut CudaMatrix<f64>,
    wave: u32,
    n: usize,
}

type Grid<'a> = std::result::Result<&'a CudaMatrix<f32>, ModelError>;

impl<T: CudaPredictor> CudaPredictor for Audited<'_, T> {
    fn input(&mut self) -> Grid<'_> {
        let x = self.model.input()?;
        if x.shape() != (self.n, INPUT)
            || x.client().service_id() != self.replies.client().service_id()
        {
            return Err(ModelError::Dimensions);
        }
        Ok(x)
    }

    fn predict(&mut self) -> Grid<'_> {
        let scores = self.model.predict()?;
        if scores.shape() != (self.n, OUTPUT)
            || scores.client().service_id() != self.replies.client().service_id()
        {
            return Err(ModelError::Dimensions);
        }
        // SAFETY: The row and wave fit the checked reply grid. Each thread
        // reads one score before the next prediction on this same stream.
        unsafe {
            record_mover::launch(
                scores.client(),
                CubeCount::Static(self.n.div_ceil(32) as u32, 1, 1),
                CubeDim::new_1d(32),
                self.wave,
                scores.arg(),
                self.replies.arg(),
            );
        }
        Ok(scores)
    }
}

#[cube(launch)]
fn record(
    wave: u32,
    action: &[u32],
    visit: &[u32],
    parent: &[u64],
    child: &[u64],
    actor: &[u32],
    discount: &[f64],
    reward: &[f64],
    value: &[f64],
    prior: &[f64],
    log: &mut [u64],
    replies: &mut [f64],
) {
    let row = ABSOLUTE_POS;
    if row < action.len() {
        let pos = 8 * ((wave as usize) * action.len() + row);
        log[pos] = action[row] as u64;
        log[pos + 1] = visit[row] as u64;
        for j in 0..3 {
            log[pos + 2 + j] = parent[3 * row + j];
            log[pos + 5 + j] = child[3 * row + j];
        }
        let offset = 72 * ((wave as usize) * action.len() + row);
        replies[offset + 1] = actor[row] as f64;
        replies[offset + 2] = discount[row];
        for j in 0..2 {
            replies[offset + 3 + j] = reward[2 * row + j];
            replies[offset + 5 + j] = value[2 * row + j];
        }
        for j in 0..65 {
            replies[offset + 7 + j] = prior[65 * row + j];
        }
    }
}

impl Trace {
    pub(super) fn new(req: Request<'_>) -> Result<Self> {
        let count = req.n * req.budget as usize * WORDS;
        Ok(if req.mode == "host" {
            let mut words = vec![0; count];
            for row in words.as_chunks_mut::<WORDS>().0 {
                row[0] = SLOTS as u64;
            }
            Self::Host { n: req.n, words }
        } else {
            Self::Device {
                n: req.n,
                matrices: Box::new((
                    CudaMatrix::from_rows(WORDS, vec![u64::MAX; count], 0)?,
                    CudaMatrix::from_rows(FIELDS, vec![f64::NAN; count / WORDS * FIELDS], 0)?,
                )),
            }
        })
    }

    pub(super) fn host(
        &mut self,
        wave: usize,
        requests: &[Expansion<'_, Othello>],
        children: &[Othello],
    ) -> Result<()> {
        let Self::Host { n, words } = self else {
            return Err("expected a host trace".into());
        };
        if requests.len() != children.len() || wave >= words.len() / (*n * WORDS) {
            return Err("invalid expansion count or wave".into());
        }
        for (r, &b) in requests.iter().zip(children) {
            if r.row >= *n || r.action >= SLOTS {
                return Err("invalid row or action".into());
            }
            let offset = (wave * *n + r.row) * WORDS;
            let record = &mut words[offset..offset + WORDS];
            if record[0] != SLOTS as u64 {
                return Err("duplicate expansion row".into());
            }
            record[0] = r.action as u64;
            record[1] = u64::from(r.visit);
            record[2..5].copy_from_slice(&state(*r.state));
            record[5..8].copy_from_slice(&state(b));
        }
        Ok(())
    }

    pub(super) fn device(
        &mut self,
        wave: usize,
        b: &CudaExpansion<'_, u64>,
        model: &mut impl CudaPredictor,
    ) -> Result<()> {
        let Self::Device { n: rows, matrices } = self else {
            return Err("expected a device trace".into());
        };
        let (log, replies) = matrices.as_mut();
        let n = *rows;
        if b.offset != 0
            || b.rollout_seed != 0
            || b.action.shape() != (n, 1)
            || b.visit.shape() != (n, 1)
            || b.state.shape() != (n, 3)
            || b.child.shape() != (n, 3)
            || b.actor.shape() != (n, 1)
            || b.discount.shape() != (n, 1)
            || b.reward.shape() != (n, 2)
            || b.value.shape() != (n, 2)
            || b.prior.shape() != (n, SLOTS)
            || log.shape().1 != WORDS
            || log.shape().0 < (wave + 1) * n
            || replies.shape() != (log.shape().0, FIELDS)
            || log.client().service_id() != b.client.service_id()
            || replies.client().service_id() != b.client.service_id()
        {
            return Err("unexpected expansion layout".into());
        }
        kernel::apply(
            &mut Audited {
                model,
                replies,
                wave: wave as u32,
                n,
            },
            b,
        )?;
        // SAFETY: The checked buffers share the search client. Each thread
        // reads one expansion after decode, writes disjoint slots in the
        // two logs and leaves the mover column intact on that stream.
        unsafe {
            record::launch(
                b.client,
                CubeCount::Static(n.div_ceil(32) as u32, 1, 1),
                CubeDim::new_1d(32),
                wave as u32,
                b.action.arg(),
                b.visit.arg(),
                b.state.arg(),
                b.child.arg(),
                b.actor.arg(),
                b.discount.arg(),
                b.reward.arg(),
                b.value.arg(),
                b.prior.arg(),
                log.arg(),
                replies.arg(),
            );
        }
        Ok(())
    }

    pub(super) fn report(self, boards: &[Othello], response: &mut Value) -> Result<()> {
        let n = boards.len();
        let (words, replies) = match self {
            Self::Host { n: rows, words } if rows == n => (words, None),
            Self::Device { n: rows, matrices } if rows == n => {
                (matrices.0.read()?, Some(matrices.1.read()?))
            }
            _ => return Err("trace row count changed".into()),
        };
        if n == 0 || words.is_empty() || !words.len().is_multiple_of(n * WORDS) {
            return Err("invalid trace length".into());
        }
        if replies
            .as_ref()
            .is_some_and(|x| x.len() != words.len() / WORDS * FIELDS)
        {
            return Err("invalid device reply count".into());
        }
        let replies = replies.as_ref().map(|r| r.as_chunks::<FIELDS>().0);
        let budget = words.len() / (n * WORDS);
        let mut previous = vec![None; n];
        let mut states = boards
            .iter()
            .map(|&b| HashSet::from([b]))
            .collect::<Vec<_>>();
        let mut logical = n;
        let mut terminals = 0;
        let mut waves = Vec::with_capacity(budget);
        for (w, wave) in words.chunks_exact(n * WORDS).enumerate() {
            let mut events: Vec<Option<Event>> = Vec::with_capacity(n);
            for (i, record) in wave.as_chunks::<WORDS>().0.iter().enumerate() {
                if record[0] == SLOTS as u64 {
                    if record[2..].iter().any(|&x| x != 0) {
                        return Err("nonzero padding state".into());
                    }
                    if let Some(r) = replies {
                        check_reply(None, &r[w * n + i])?;
                    }
                    events.push(None);
                    continue;
                }
                let action = u8::try_from(record[0])?;
                let visit = u32::try_from(record[1])?;
                let mut b = Othello {
                    own: record[2],
                    opp: record[3],
                    to_move: (record[4] & 1) as u8,
                    passes: u8::try_from(record[4] >> 1)?,
                };
                let mut legal = Vec::new();
                b.legal_moves(&mut legal);
                if visit as usize >= budget
                    || previous[i].is_some_and(|v| visit <= v)
                    || !states[i].contains(&b)
                    || terminal(b)
                    || !legal.contains(&action)
                {
                    return Err("invalid expansion in trace".into());
                }
                previous[i] = Some(visit);
                b.play(action);
                if record[5..] != state(b) {
                    return Err("transition disagrees with the reference board".into());
                }
                if let Some(r) = replies {
                    check_reply(Some(b), &r[w * n + i])?;
                }
                states[i].insert(b);
                let done = terminal(b);
                logical += 1;
                terminals += usize::from(done);
                events.push(Some((visit, action, record[2], record[3], record[4], done)));
            }
            waves.push(events);
        }
        response["trace"] = json!(waves);
        response["logical"] = json!(logical);
        response["terminal"] = json!(terminals);
        response["padding"] = json!((budget + 1) * n - logical);
        Ok(())
    }
}

// Reconstruct the expected reply from the independently replayed child and
// the mover head. A stored zero still denotes a legal slot. Only -1 masks it.
pub(super) fn check_reply(child: Option<Othello>, row: &[f64; FIELDS]) -> Result<()> {
    let mover = row[0];
    if !(-1. ..=1.).contains(&mover) {
        return Err("invalid device mover prediction".into());
    }
    let mut legal = [false; SLOTS];
    let (actor, discount, black) = if let Some(b) = child {
        let black = if terminal(b) {
            f64::from(b.black_lead().signum())
        } else {
            let mut moves = Vec::new();
            b.legal_moves(&mut moves);
            for a in moves {
                legal[usize::from(a)] = true;
            }
            if b.to_move == 0 { mover } else { -mover }
        };
        (f64::from(b.to_move), 1., black)
    } else {
        // The search resets actors to the unwritten sentinel on every round.
        (f64::from(u32::MAX), 0., 0.)
    };
    if row[1..5] != [actor, discount, 0., 0.] {
        return Err("invalid device actor, discount or reward".into());
    }
    if row[5..7] != [black, -black] {
        return Err("device values disagree with the reference board".into());
    }
    for (allowed, &weight) in legal.into_iter().zip(&row[7..]) {
        let valid = if allowed {
            weight.is_finite() && weight >= 0.
        } else {
            weight == -1.
        };
        if !valid {
            return Err("device prior mask disagrees with the reference board".into());
        }
    }
    Ok(())
}
