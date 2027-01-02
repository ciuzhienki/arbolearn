//! Pure execution. The four methods share proposal and model calls.
use super::{Model, Result, Root};
use arbolearn::sampled::{Error, Tree, TreeConfig};
use std::ops::ControlFlow::{Break, Continue};

pub(super) const FULL: u8 = 0;
pub(super) const ONCE: u8 = 1;
pub(super) const EXTERNAL: u8 = 2;
pub(super) const CACHE: u8 = 3;

#[derive(Default)]
pub(super) struct Diagnostics {
    pub lead: u32,
    pub exact_tie: bool,
    pub rewards: f64,
    pub squares: f64,
}

pub(super) struct Pick<A> {
    pub slot: usize,
    pub action: A,
    pub visits: u32,
    pub requests: u32,
    pub diagnostics: Diagnostics,
}

// With at least two possible slots, `settled_slot` requires a lead of at least the remaining visits minus one. Each vote increases the lead by at most one and spends one visit.
fn next_check<S, A: Copy>(tree: &Tree<S, A>, budget: u32) -> u32 {
    let (mut top, mut second) = (0_u32, 0_u32);
    for m in tree.policy() {
        second = second.max(top.min(m.visits));
        top = top.max(m.visits);
    }
    let now = tree.completed();
    let remaining = budget - now;
    now + remaining
        .saturating_sub(1 + top - second)
        .div_ceil(2)
        .max(1)
}

pub(super) fn play<const HOW: u8, const AUDIT: bool, S: Model>(
    (state, seed): &Root<S>,
    config: TreeConfig,
) -> Result<Pick<S::Action>> {
    let mut tree = Tree::new(state.clone(), config, *seed)?;
    let mut d = Diagnostics::default();
    let mut check_at = (config.simulations / 2).max(1);
    let mut answer = None;
    loop {
        let propose = |_: &S, slot: usize, rng: &mut arbolearn::rng::Rng| {
            Ok::<_, Error>(S::propose(slot, rng))
        };
        let req = if HOW == CACHE {
            match tree.try_recommend(propose)? {
                Break(chosen) => {
                    answer = Some(chosen);
                    break;
                }
                Continue(request) => request,
            }
        } else {
            let Some(request) = tree.try_request(propose)? else {
                break;
            };
            request
        };
        let step = req.state.simulate(req.action, req.seed)?;
        if AUDIT && HOW == FULL {
            d.rewards += step.reward;
            d.squares += step.reward * step.reward;
        }
        let edge = step.backup(0.99);
        tree.resolve(edge, 0., (!step.end.done()).then_some(step.observation))?;
        if HOW == EXTERNAL && tree.completed() >= check_at {
            if let Some(slot) = tree.settled_slot() {
                answer = Some((slot, tree.policy().nth(slot).ok_or("missing slot")?.action));
                break;
            }
            check_at = next_check(&tree, config.simulations);
        }
    }
    let (slot, action) = if HOW == FULL {
        let outcome = tree.outcome().ok_or("empty tree")?;
        let slot = outcome.best_slot().ok_or("no visit leader")?;
        let winner = outcome.policy.get(slot).ok_or("missing leader")?;
        if AUDIT {
            let mut second = 0_u32;
            for (i, other) in outcome.policy.iter().enumerate() {
                if i != slot {
                    second = second.max(other.visits);
                    d.exact_tie |= other.visits == winner.visits && other.mean == winner.mean;
                }
            }
            d.lead = winner.visits - second;
        }
        (slot, winner.action)
    } else if let Some(chosen) = answer {
        chosen
    } else {
        // A request can exhaust the budget with cached simulations alone.
        let slot = tree.settled_slot().ok_or("missing final visit leader")?;
        let action = tree.policy().nth(slot).ok_or("missing slot")?.action;
        (slot, action)
    };
    Ok(Pick {
        slot,
        action,
        visits: tree.completed(),
        requests: tree.samples(),
        diagnostics: d,
    })
}

pub(super) fn digest<S: Model>(hash: u64, picked: &Pick<S::Action>) -> u64 {
    hash.rotate_left(19) ^ S::bits(picked.action).rotate_left(11) ^ picked.slot as u64
}
