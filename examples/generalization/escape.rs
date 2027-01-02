//! Use clean departures to break ties between apparently safe primitives.
use super::*;

#[derive(Clone, Copy, Default)]
struct Signals {
    exits: u8,
    falls: u8,
}

impl Signals {
    fn read(pilot: &Pilot, s: usize, state: &State, data: &Evidence) -> Result<Self> {
        let key = pilot
            .states
            .iter()
            .position(|&x| x == s)
            .ok_or("unknown state")?;
        let mut signals = Self::default();
        for (slot, audit) in data.audits.iter().enumerate() {
            let action = outer(state, slot)?;
            if action == 4 {
                continue;
            }
            let button = pilot
                .actions
                .iter()
                .position(|&x| x == action)
                .ok_or("unknown action")?;
            let setup = &pilot.graph.edges[key][button];
            // Compare labels only within each observation stream.
            if setup.next.keys().any(|&t| t != key)
                || audit.outcomes.keys().any(|&(t, _, fell)| !fell && t != s)
            {
                signals.exits |= 1 << action;
            }
            if setup.falls + audit.falls + data.vote.first[slot].whole_falls > 0 {
                signals.falls |= 1 << action;
            }
        }
        Ok(signals)
    }

    fn choose(self, original: usize, enabled: bool) -> usize {
        let candidates = self.exits & !self.falls;
        if enabled
            && original < 4
            && self.exits & (1 << original) == 0
            && candidates.is_power_of_two()
        {
            candidates.trailing_zeros() as usize
        } else {
            original
        }
    }
}

#[test]
fn only_a_unique_clean_exit_can_replace_a_primitive() {
    let signals = Signals {
        exits: 0b0110,
        falls: 0b0010,
    };
    assert_eq!(signals.choose(0, true), 2);
    assert_eq!(signals.choose(0, false), 0);
    assert_eq!(signals.choose(1, true), 1);
    assert_eq!(signals.choose(4, true), 4);
    for falls in [0, 0b0110] {
        assert_eq!(Signals { falls, ..signals }.choose(0, true), 0);
    }
}

// Compute both decisions from one budget. A Whole state exports no signals.
fn readout(
    task: &Task<'_>,
    pilot: &Pilot,
    s: usize,
    seed: u64,
    cap: usize,
    adaptive: bool,
) -> Result<(usize, usize, Signals)> {
    let state = task.root(s)?;
    if adaptive {
        let data = task.evidence(&state, seed, cap, Mode::Adaptive)?;
        let chosen = outer(&state, data.choose(Mode::Adaptive)?)?;
        Ok((chosen, data.probes, Signals::read(pilot, s, &state, &data)?))
    } else {
        let mut vote = task.search(&state, seed, cap)?;
        let best = vote.outcome.best().ok_or("empty root")?;
        vote.outcome
            .policy
            .retain(|m| vote.first[m.action].whole_falls == 0);
        Ok((
            outer(&state, vote.outcome.best().unwrap_or(best))?,
            0,
            Signals::default(),
        ))
    }
}

fn collect_one(id: u64, out: &mut impl Write) -> Result<()> {
    let fit = learn(id)?;
    for (law, p) in LAWS.into_iter().enumerate() {
        let model = arena(p)?;
        let pilot = Pilot::observe(&model, 15_000_000 + id)?;
        let errors = pilot.graph.disagreements();
        let falls = local_falls(&pilot);
        write!(out, "escape,pilot,{id},{law},{errors},")?;
        for n in falls {
            write!(out, "{n}")?;
        }
        writeln!(out)?;
        let menus = fit(&pilot)?;
        for (menu, skills) in menus.iter().enumerate() {
            if let Some(k) = menus[..menu].iter().position(|m| m == skills) {
                writeln!(out, "escape,same,{menu},{k}")?;
                continue;
            }
            let task = Task {
                skills,
                model: &model,
            };
            let policy = Policy::from_task(&task)?;
            write!(out, "escape,menu,{menu},{},", policy.start)?;
            for action in policy.inner {
                write!(out, "{}", action.map_or(Ok('-'), digit)?)?;
            }
            writeln!(out)?;
            for offset in 0..TRIALS {
                for cap in [96, 768] {
                    let mut streams = Rng::new(16_000_000 + 128 * id + offset);
                    let mut guard = [0; LIVE];
                    let mut updated = [0; LIVE];
                    let mut flags = [Signals::default(); LIVE];
                    write!(out, "escape,guard,{offset},{cap},")?;
                    for s in 0..LIVE {
                        let active = probe(errors, cap, falls[s]);
                        let (a, cost, evidence) =
                            readout(&task, &pilot, s, streams.next_u64(), cap, active)?;
                        assert_eq!(evidence.choose(a, false), a);
                        guard[s] = a;
                        updated[s] = evidence.choose(a, true);
                        flags[s] = evidence;
                        write!(out, "{cost},")?;
                    }
                    for row in flags {
                        write!(out, "{:x}", row.exits)?;
                    }
                    write!(out, ",")?;
                    for row in flags {
                        write!(out, "{:x}", row.falls)?;
                    }
                    write!(out, ",")?;
                    score(out, &task, &policy, &guard)?;
                    if updated != guard {
                        write!(out, "escape,move,")?;
                        score(out, &task, &policy, &updated)?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "collect paired local decisions with and without the substitution"]
fn collect() -> Result<()> {
    let id: u64 = std::env::var("ARBOLEARN_HISTORY")
        .unwrap_or_else(|_| "0".to_string())
        .parse()?;
    if id >= 10000 {
        return Err("history out of range".into());
    }
    let mut rows = vec![b'\n'];
    collect_one(id, &mut rows)?;
    print!("{}", std::str::from_utf8(&rows)?);
    Ok(())
}

// Diagnostic only. The prior cases come from filtering the archived Guard scores.
#[test]
#[ignore = "inspect the evidence behind earlier severe reset outcomes"]
fn prior() -> Result<()> {
    let cases = std::env::var("ARBOLEARN_CASES").unwrap_or_else(|_| "800 8 0 5".to_string());
    println!();
    for line in cases.lines() {
        let mut row = line.split_whitespace();
        let id = row.next().ok_or("history")?.parse::<u64>()?;
        let offset = row.next().ok_or("offset")?.parse::<u64>()?;
        let menu = row.next().ok_or("menu")?.parse::<usize>()?;
        let law = row.next().ok_or("law")?.parse::<usize>()?;
        if id >= 10000
            || offset >= TRIALS
            || menu >= 3
            || !matches!(law, 5 | 6)
            || row.next().is_some()
        {
            return Err("bad prior case".into());
        }
        let model = arena(LAWS[law])?;
        let pilot = Pilot::observe(&model, 15_000_000 + id)?;
        let menus = learn(id)?(&pilot)?;
        let task = Task {
            skills: &menus[menu],
            model: &model,
        };
        let root = model.start();
        let state = task.root(root)?;
        let mut streams = Rng::new(16_000_000 + 128 * id + offset);
        for _ in 0..root {
            streams.next_u64();
        }
        let seed = streams.next_u64();
        for cap in [96, 768] {
            let data = task.evidence(&state, seed, cap, Mode::Adaptive)?;
            let chosen = outer(&state, data.choose(Mode::Adaptive)?)?;
            let flags = Signals::read(&pilot, root, &state, &data)?;
            print!(
                "prior,{id},{offset},{menu},{law},{cap},{chosen},{:x},{:x}",
                flags.exits, flags.falls
            );
            for slot in 0..state.count() {
                let a = outer(&state, slot)?;
                let button = pilot
                    .actions
                    .iter()
                    .position(|&x| x == a)
                    .ok_or("unknown action")?;
                let audit = &data.audits[slot];
                let setup = &pilot.graph.edges[pilot.graph.reset][button];
                print!(",{a},{},{},{}", setup.falls, audit.n, audit.falls);
            }
            println!();
        }
    }
    Ok(())
}
