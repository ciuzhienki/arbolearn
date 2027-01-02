//! Reuse the panel's world and vote while charging individual primitive model calls.
//! See docs/performance/generalization/transfer-budget/protocol.md.

#[path = "risk.rs"]
mod risk;

use super::*;
use crate::{BUDGET, tasks, transfer};
use arbolearn::{
    rl::{
        End,
        mdp::Mdp,
        options::{Options, Skills},
    },
    sampled::{Outcome, Session},
};
use arbolearn_envs::CliffWalking;
use std::{io::Write, num::NonZeroUsize};

type State = Discrete<usize, usize>;

// The archived corridor always releases within 11 primitives. Fitted
// correspondences on new dynamics can revisit a key, so cap their duration.
const COMMAND_LIMIT: usize = 12;

#[derive(Clone, Copy, Default)]
struct FirstSteps {
    visits: u32,
    falls: u32,
    first_fell: bool,
    whole_falls: u32,
}

impl FirstSteps {
    fn record(&mut self, safe: bool, fell: bool) {
        self.whole_falls += u32::from(fell);
        if self.visits == 0 {
            self.first_fell = !safe;
        }
        self.visits += 1;
        self.falls += u32::from(!safe);
    }
}

struct Vote {
    outcome: Outcome<usize>,
    visits: u32,
    discarded: usize,
    first: Vec<FirstSteps>,
}

impl Vote {
    fn command(&self, state: &State) -> Result<usize> {
        let slot = self.outcome.best().ok_or("empty vote")?;
        state.action(slot).ok_or_else(|| "bad slot".into())
    }

    // Deterministic model only. A single sampled transition is not a safety
    // certificate for a stochastic command, or for the rest of a skill.
    fn reuse(&self, state: &State) -> Result<(usize, usize)> {
        let mut mask = 0;
        for vote in &self.outcome.policy {
            let slot = vote.action;
            let evidence = self.first.get(slot).ok_or("unobserved vote")?;
            if evidence.falls != 0 && evidence.falls != evidence.visits {
                return Err("inconsistent initial transition".into());
            }
            mask |= 1 << state.action(slot).ok_or("invalid command")?;
        }
        let mut filtered = self.outcome.clone();
        filtered
            .policy
            .retain(|m| self.first.get(m.action).is_some_and(|e| e.falls == 0));
        let slot = filtered.best().ok_or("no observed safe command")?;
        Ok((state.action(slot).ok_or("invalid safe slot")?, mask))
    }
}

struct Task<'a> {
    skills: &'a Skills<usize>,
    model: &'a Mdp,
}

impl<'a> Task<'a> {
    fn options(&self) -> Result<Options<&'a Skills<usize>>> {
        Ok(Options::new(
            self.skills,
            1.,
            NonZeroUsize::new(COMMAND_LIMIT).ok_or("limit")?,
        )?)
    }

    fn root(&self, s: usize) -> Result<State> {
        let view = Discrete::new(s, self.model.legal(s).ok_or("state")?.to_vec());
        Ok(self.options()?.menu(transfer::aligned(view))?)
    }

    fn search(&self, root: &State, seed: u64, cap: usize) -> Result<Vote> {
        let simulated = Cell::new(0);
        let calls = Cell::new(0);
        let partial = Cell::new(false);
        let first = Cell::new(None);
        let mut known = vec![FirstSteps::default(); root.count()];
        let failure = RefCell::new(None);
        let options = RefCell::new(self.options()?);
        let model = |s: &State, a: &usize, rng: &mut Rng, remaining: usize| {
            let room = remaining.min(cap - calls.get());
            let at_root = first.get().is_none();
            let mut fell = false;
            let (mut next, duration) =
                tasks::traverse(&mut options.borrow_mut(), s, a, room, |k, action| {
                    calls.set(calls.get() + 1);
                    let step = self.model.sample(k, action, rng)?;
                    fell |= step.reward <= -100.;
                    if first.get().is_none() {
                        first.set(Some((*a, !fell, fell)));
                    }
                    Ok(step)
                })?;
            if at_root {
                // Include each primitive until the first command releases.
                let (command, safe, _) = first.get().ok_or("empty root")?;
                first.set(Some((command, safe, fell)));
            }
            if calls.get() == cap && duration < remaining && next.end != End::Terminated {
                partial.set(true);
                next.end = End::Truncated;
            }
            Ok((next, duration))
        };
        let world = |rng: &mut Rng| World {
            observation: root.clone(),
            model: &model,
            rng: Rng::new(rng.next_u64()),
            remaining: DEPTH,
            edge: None,
            simulated: &simulated,
            failure: &failure,
        };
        let config = Trial {
            seed,
            budget: u32::try_from(cap)?,
        }
        .config(seed);
        let mut session = Session::new(0, config)?;
        let mut saved = None;
        while calls.get() < cap {
            let before = calls.get();
            first.set(None);
            let step = session.rollouts(1, world);
            if let Some(error) = failure.take() {
                return Err(error);
            }
            if step? != 1
                || calls.get() <= before
                || calls.get() > cap
                || calls.get() != simulated.get()
            {
                return Err("model work mismatch".into());
            }
            if partial.get() {
                break;
            }
            let (command, safe, fell) = first.get().ok_or("empty simulation")?;
            let slot = root
                .actions
                .iter()
                .position(|&a| a == command)
                .ok_or("missing root command")?;
            known
                .get_mut(slot)
                .ok_or("bad root slot")?
                .record(safe, fell);
            // Save the last complete vote *before* entering a possibly short final simulation.
            if cap - calls.get() < DEPTH {
                let visits = session.completed();
                let outcome = session.outcome().ok_or("missing vote")?;
                saved = Some(Vote {
                    outcome: Trial {
                        seed,
                        budget: visits,
                    }
                    .validated(outcome)?,
                    visits,
                    discarded: cap - calls.get(),
                    first: known.clone(),
                });
            }
        }
        if calls.get() != cap {
            return Err("search left calls unspent".into());
        }
        let vote = saved.ok_or("no completed simulation")?;
        for movement in &vote.outcome.policy {
            let sampled = vote.first.get(movement.action).ok_or("bad vote")?;
            if sampled.visits != movement.visits || sampled.visits == 0 {
                return Err("first steps do not match completed visits".into());
            }
        }
        Ok(vote)
    }

    fn guarded(&self, state: &State, seed: u64, cap: usize) -> Result<(Vote, usize)> {
        let mut options = self.options()?;
        let mut rng = Rng::new(seed);
        let mut safe = Vec::new();
        let mut probes = 0;
        for command in &state.actions {
            let (next, _) = tasks::traverse(&mut options, state, command, 1, |s, a| {
                probes += 1;
                Ok(self.model.sample(s, a, &mut rng)?)
            })?;
            safe.push(next.reward > -100.);
        }
        if probes != state.count() || probes >= cap {
            return Err("invalid probe budget".into());
        }
        let short = self.search(state, seed, cap - probes)?;
        let mut filtered = short.outcome.clone();
        filtered
            .policy
            .retain(|m| safe.get(m.action) == Some(&true));
        let slot = filtered
            .best()
            .or_else(|| safe.iter().position(|&ok| ok))
            .ok_or("no safe action")?;
        Ok((short, state.action(slot).ok_or("bad safe slot")?))
    }

    // These transitions are for independent offline scoring. They never enter a search.
    fn menu(&self, out: &mut impl Write) -> Result<()> {
        let mut options = self.options()?;
        for s in 0..=36 {
            let state = self.root(s)?;
            for command in &state.actions {
                let mut sequence = String::new();
                let mut rng = Rng::new(0);
                let (row, duration) =
                    tasks::traverse(&mut options, &state, command, LIMIT, |k, a| {
                        sequence.push(digit(a)?);
                        Ok(self.model.sample(k, a, &mut rng)?)
                    })?;
                assert_eq!(sequence.len(), duration);
                writeln!(out, "menu,{s},{command},{sequence},{}", row.reward)?;
            }
        }
        Ok(())
    }
}

fn digit(action: usize) -> Result<char> {
    char::from_digit(u32::try_from(action)?, 4).ok_or_else(|| "not a primitive".into())
}

#[test]
fn a_partial_simulation_is_charged_but_never_votes() -> Result<()> {
    let cliff = CliffWalking::default().model()?;
    let empty = Skills::discover(&[], 4..8)?;
    let task = Task {
        skills: &empty,
        model: &cliff,
    };
    let state = task.root(36)?;
    let one = task.search(&state, 42, DEPTH)?;
    let plus = task.search(&state, 42, DEPTH + 1)?;
    assert_eq!(one.visits, 1);
    assert_eq!(one.outcome, plus.outcome);
    assert_eq!(plus.discarded, 1);
    assert!(task.search(&state, 42, 1).is_err());
    let (skills, ..) = transfer::discover()?;
    let task = Task {
        skills: &skills,
        model: &cliff,
    };
    for s in 0..=36 {
        let state = task.root(s)?;
        let (short, guarded) = task.guarded(&state, 42, 96)?;
        let mut options = task.options()?;
        let (next, _) = tasks::traverse(&mut options, &state, &guarded, 1, |k, a| {
            Ok(cliff.sample(k, a, &mut Rng::new(42))?)
        })?;
        assert_eq!(next.reward, -1.);
        assert_eq!(
            short.outcome,
            task.search(&state, 42, 96 - state.count())?.outcome
        );
    }
    Ok(())
}

#[test]
#[ignore = "reconstruct two panels at matched primitive model-call cost"]
fn collect() -> Result<()> {
    panel([2_277_001, 2_387_001], false)
}

#[test]
#[ignore = "replay the independent panels for reusing observed transitions"]
fn reuse() -> Result<()> {
    panel([2_477_001, 2_587_001], true)
}

// A rightward command may continue past the last initiation state (33).
// A slip off the demonstration row must return control at the very next step.
#[test]
fn the_transferred_skill_stops_on_either_side_of_the_corridor() -> Result<()> {
    let (skills, ..) = transfer::discover()?;
    let model = CliffWalking::slippery().model()?;
    let task = Task {
        skills: &skills,
        model: &model,
    };
    for last in 24..=34 {
        for up in [false, true] {
            let mut options = task.options()?;
            let mut expected = 24;
            let (_, duration) =
                tasks::traverse(&mut options, &task.root(24)?, &4, LIMIT, |s, a| {
                    assert_eq!((s, a), (expected, 1));
                    expected += 1;
                    let next = if s < last {
                        s + 1
                    } else if up {
                        s - 12
                    } else {
                        36
                    };
                    let reward = if next == 36 && s > 24 { -100. } else { -1. };
                    Ok(Step::new(Discrete::new(next, [0, 1, 2, 3]), reward))
                })?;
            assert_eq!(duration, last - 24 + 1);
        }
    }
    Ok(())
}

#[test]
#[ignore = "save complete root votes and first-step counts for slippery CliffWalking"]
fn slippery() -> Result<()> {
    let cliff = CliffWalking::slippery().model()?;
    let empty = Skills::discover(&[], 4..8)?;
    let (skills, paths, work) = transfer::discover()?;
    assert_eq!(
        (paths, work.initial_rows, work.recurrent_rows),
        (16, 194, 3036)
    );
    let mut out = vec![b'\n'];
    for first in [3_277_001, 3_387_001] {
        for seed in first..first + 128 {
            let mut stream = Rng::new(seed);
            for s in 0..=36 {
                let search = stream.next_u64();
                for (menu, library) in [(0, &empty), (1, &skills)] {
                    let task = Task {
                        skills: library,
                        model: &cliff,
                    };
                    let state = task.root(s)?;
                    for cap in [96, 768] {
                        let vote = task.search(&state, search, cap)?;
                        write!(
                            out,
                            "slip,{seed},{s},{menu},{cap},{},{},{}",
                            vote.visits,
                            vote.discarded,
                            vote.command(&state)?
                        )?;
                        for m in &vote.outcome.policy {
                            let command = state.action(m.action).ok_or("illegal command")?;
                            let evidence = vote.first.get(m.action).ok_or("missing evidence")?;
                            write!(
                                out,
                                ",{command},{},{},{},{}",
                                m.visits,
                                m.mean,
                                u8::from(evidence.first_fell),
                                evidence.falls
                            )?;
                        }
                        writeln!(out)?;
                    }
                }
            }
        }
    }
    print!("{}", std::str::from_utf8(&out)?);
    Ok(())
}

fn panel(starts: [u64; 2], reuse: bool) -> Result<()> {
    let cliff = CliffWalking::default().model()?;
    let empty = Skills::discover(&[], 4..8)?;
    let (skills, paths, work) = transfer::discover()?;
    let mut out = Vec::new();
    writeln!(
        out,
        "\nsource,{paths},{},{}",
        work.initial_rows, work.recurrent_rows
    )?;
    Task {
        skills: &skills,
        model: &cliff,
    }
    .menu(&mut out)?;
    for seed in [
        1873026, 1874001, 1874026, 1875004, 1875016, 1875018, 1876012, 1876031,
    ] {
        for budget in [1, BUDGET] {
            let mut path = String::new();
            let row = tasks::trace_transfer(Trial { seed, budget }, &skills, &cliff, |a| {
                path.push_str(&a.to_string())
            })?;
            writeln!(
                out,
                "path,{seed},{budget},{path},{},{},{}",
                row.score, row.roots, row.simulated
            )?;
        }
    }
    for first in starts {
        for seed in first..first + 128 {
            let mut stream = Rng::new(seed);
            for s in 0..=36 {
                let search = stream.next_u64();
                for (use_skill, menu) in [(0, &empty), (1, &skills)] {
                    let task = Task {
                        skills: menu,
                        model: &cliff,
                    };
                    let state = task.root(s)?;
                    for cap in [96, 768] {
                        let full = task.search(&state, search, cap)?;
                        let (short, guarded) = task.guarded(&state, search, cap)?;
                        write!(
                            out,
                            "root,{seed},{s},{use_skill},{cap},{},{},{},{guarded},{},{},{},{}",
                            state.count(),
                            full.command(&state)?,
                            short.command(&state)?,
                            full.visits,
                            full.discarded,
                            short.visits,
                            short.discarded
                        )?;
                        if reuse {
                            let (command, mask) = full.reuse(&state)?;
                            write!(out, ",{command},{mask}")?;
                        }
                        writeln!(out)?;
                    }
                }
            }
        }
    }
    print!("{}", std::str::from_utf8(&out)?);
    Ok(())
}
