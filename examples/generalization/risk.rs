//! Match primitive-call budgets between extra search and whole-command
//! risk probes. The decision only sees transitions sampled at its own root.

#[path = "shift.rs"]
mod shift;

use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Full,
    Uniform,
    First,
    Adaptive,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Uniform => "uniform",
            Self::First => "first",
            Self::Adaptive => "adaptive",
        }
    }
}

// Half prior mass on a safe command and half on Uniform(0,1). After n
// clean samples the posterior mass on the continuous part is 1/(n+2).
fn risk(n: u32, hits: u32) -> f64 {
    let d = f64::from(n) + 2.;
    if hits == 0 {
        1. / (d * d)
    } else {
        (1. + f64::from(hits)) / d
    }
}

#[derive(Default)]
struct Audit {
    n: u32,
    first: u32,
    falls: u32,
    // The physical successor is kept exclusively for a separate offline planner.
    outcomes: BTreeMap<(usize, usize, bool), u32>,
}

impl Audit {
    fn hits(&self, mode: Mode) -> u32 {
        if mode == Mode::First {
            self.first
        } else {
            self.falls
        }
    }

    fn priority(&self, mode: Mode, cap: usize) -> Option<f64> {
        let hits = self.hits(mode);
        let p = risk(self.n, hits);
        // Tighten the stopping threshold as more calls become available.
        let tolerance = risk((cap / 12 + 6) as u32, 0);
        (hits == 0 && p > tolerance).then_some(p)
    }
}

fn allocate(audits: &[Audit], mode: Mode, attempt: usize, cap: usize) -> Option<usize> {
    if mode == Mode::Full {
        return None;
    }
    if mode == Mode::Uniform {
        return Some(attempt % audits.len());
    }
    let mut best = None;
    for (i, row) in audits.iter().enumerate() {
        if let Some(p) = row.priority(mode, cap)
            && best.is_none_or(|(_, value)| p > value)
        {
            best = Some((i, p));
        }
    }
    best.map(|(i, _)| i)
}

struct Evidence {
    probes: usize,
    audits: Vec<Audit>,
    vote: Vote,
}

impl Task<'_> {
    fn evidence(&self, state: &State, seed: u64, cap: usize, mode: Mode) -> Result<Evidence> {
        if cap < 4 * DEPTH || state.count() == 0 {
            return Err("invalid budget or menu".into());
        }
        let mut audits: Vec<_> = (0..state.count()).map(|_| Audit::default()).collect();
        let mut options = self.options()?;
        let mut source = Rng::new(seed ^ 0x4155_4449_5453);
        let mut streams: Vec<_> = (0..state.count())
            .map(|_| Rng::new(source.next_u64()))
            .collect();
        let mut probes = 0;
        let mut attempt = 0;
        while probes < cap / 2 {
            let Some(slot) = allocate(&audits, mode, attempt, cap) else {
                break;
            };
            let command = state.action(slot).ok_or("probe slot")?;
            let audit = audits.get_mut(slot).ok_or("missing probe")?;
            let stream = streams.get_mut(slot).ok_or("missing stream")?;
            let mut first = None;
            let mut fell = false;
            let mut dest = None;
            let before = probes;
            // A final command may cross the soft audit allocation. Never
            // censor a long or failing skill. Always leave a full simulation.
            let room = (cap - probes - DEPTH).min(LIMIT);
            let (_, duration) = tasks::traverse(&mut options, state, &command, room, |s, a| {
                let step = self.model.sample(s, a, stream)?;
                probes += 1;
                fell |= step.reward <= -100.;
                first.get_or_insert(fell);
                dest = Some(step.observation.state);
                Ok(step)
            })?;
            if probes - before != duration || duration >= room || duration >= DEPTH {
                return Err("unresolved command or inconsistent cost".into());
            }
            audit.n += 1;
            audit.first += u32::from(first.ok_or("empty probe")?);
            audit.falls += u32::from(fell);
            *audit
                .outcomes
                .entry((dest.ok_or("no successor")?, duration, fell))
                .or_default() += 1;
            attempt += 1;
        }
        let vote = self.search(state, seed, cap - probes)?;
        Ok(Evidence {
            probes,
            audits,
            vote,
        })
    }
}

impl Evidence {
    fn choose(&self, mode: Mode) -> Result<usize> {
        let probabilities: Vec<_> = self
            .audits
            .iter()
            .zip(&self.vote.first)
            .map(|(a, v)| {
                let hits = if mode == Mode::First {
                    v.falls
                } else {
                    v.whole_falls
                };
                risk(a.n + v.visits, a.hits(mode) + hits)
            })
            .collect();
        let minimum = probabilities
            .iter()
            .copied()
            .reduce(f64::min)
            .ok_or("empty root")?;
        let mut kept = self.vote.outcome.clone();
        kept.policy.retain(|m| {
            probabilities
                .get(m.action)
                .is_some_and(|&p| p <= minimum + 0.01)
        });
        // Small search budgets can leave every low-risk command unvisited.
        // Choose the least risky audited command, preserving legal order on ties.
        kept.best()
            .or_else(|| probabilities.iter().position(|&p| p == minimum))
            .ok_or_else(|| "no candidate".into())
    }

    fn write(&self, state: &State, mode: Mode, out: &mut impl Write) -> Result<()> {
        let selected = state.action(self.choose(mode)?).ok_or("selected slot")?;
        write!(
            out,
            ",{},{},{},{},{},{}",
            mode.name(),
            self.probes,
            self.vote.visits,
            self.vote.discarded,
            self.vote.command(state)?,
            selected
        )?;
        let movements = &self.vote.outcome.policy;
        let untouched = (0..state.count()).filter(|i| !movements.iter().any(|m| m.action == *i));
        for slot in movements.iter().map(|m| m.action).chain(untouched) {
            let command = state.action(slot).ok_or("illegal command")?;
            let v = self.vote.first.get(slot).ok_or("missing vote")?;
            let mean = movements
                .iter()
                .find(|m| m.action == slot)
                .map_or(0., |m| m.mean);
            let a = self.audits.get(slot).ok_or("missing evidence")?;
            write!(
                out,
                ",{command},{},{mean},{},{},{},{},{},",
                v.visits, v.falls, v.whole_falls, a.n, a.first, a.falls
            )?;
            for ((dest, duration, fell), count) in &a.outcomes {
                let code = (48 * duration + dest) * 2 + usize::from(*fell);
                write!(out, "{code}.{count}/")?;
            }
        }
        writeln!(out)?;
        Ok(())
    }
}

fn panel(first: u64, count: u64, out: &mut impl Write) -> Result<()> {
    let model = CliffWalking::slippery().model()?;
    let empty = Skills::discover(&[], 4..8)?;
    let (skills, ..) = transfer::discover()?;
    for seed in first..first.checked_add(count).ok_or("seed range")? {
        let mut stream = Rng::new(seed);
        for s in 0..=36 {
            let search = stream.next_u64();
            for (menu, library) in [(0, &empty), (1, &skills)] {
                let task = Task {
                    skills: library,
                    model: &model,
                };
                let state = task.root(s)?;
                for cap in [96, 768] {
                    for mode in [Mode::Full, Mode::Uniform, Mode::First, Mode::Adaptive] {
                        let evidence = task.evidence(&state, search, cap, mode)?;
                        write!(out, "risk,{seed},{s},{menu},{cap}")?;
                        evidence.write(&state, mode, out)?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "matched root decisions for the adaptive risk study"]
fn collect() -> Result<()> {
    let number = |name, default| -> Result<u64> {
        match std::env::var(name) {
            Ok(text) => Ok(text.parse()?),
            Err(std::env::VarError::NotPresent) => Ok(default),
            Err(error) => Err(error.into()),
        }
    };
    let first = number("ARBOLEARN_RISK_FIRST", 3_877_001)?;
    let count = number("ARBOLEARN_RISK_COUNT", 16)?;
    if count == 0 {
        return Err("expected at least one seed".into());
    }
    let mut out = vec![b'\n'];
    panel(first, count, &mut out)?;
    print!("{}", std::str::from_utf8(&out)?);
    Ok(())
}

#[test]
fn clean_samples_leave_residual_risk_and_guide_the_next_call() {
    assert_eq!(risk(0, 0), 0.25);
    assert_eq!(risk(2, 0), 0.0625);
    assert_eq!(risk(2, 1), 0.5);
    let mut rows = [Audit::default(), Audit::default()];
    assert_eq!(allocate(&rows, Mode::Adaptive, 0, 96), Some(0));
    rows[0].n = 1;
    assert_eq!(allocate(&rows, Mode::Adaptive, 1, 96), Some(1));
    rows[1].n = 14;
    rows[0].falls = 1;
    assert_eq!(allocate(&rows, Mode::Adaptive, 15, 96), None);
    assert_eq!(allocate(&rows, Mode::Adaptive, 15, 768), Some(1));
    assert_eq!(allocate(&rows, Mode::First, 15, 96), Some(0));
    assert_eq!(allocate(&rows, Mode::Uniform, 15, 96), Some(1));
}

#[test]
fn later_falls_count_and_every_primitive_is_paid_for() -> Result<()> {
    let model = CliffWalking::slippery().model()?;
    let (skills, ..) = transfer::discover()?;
    let task = Task {
        skills: &skills,
        model: &model,
    };
    let state = task.root(24)?;
    let skill = state
        .actions
        .iter()
        .position(|&a| a == 4)
        .ok_or("missing skill")?;
    let mut later = 0;
    let mut search_later = 0;
    for seed in 0..32 {
        let e = task.evidence(&state, seed, 768, Mode::Adaptive)?;
        let a = &e.audits[skill];
        assert_eq!(a.first, 0);
        later += a.falls;
        search_later += e.vote.first[skill].whole_falls;
        let calls: usize = e
            .audits
            .iter()
            .flat_map(|p| &p.outcomes)
            .map(|((_, d, _), n)| d * (*n as usize))
            .sum();
        assert_eq!(calls, e.probes);
        assert!(calls + e.vote.discarded + (e.vote.visits as usize) <= 768);
        assert!(calls + e.vote.discarded + (e.vote.visits as usize) * DEPTH >= 768);
    }
    assert!(later > 0 && search_later > 0);
    Ok(())
}
