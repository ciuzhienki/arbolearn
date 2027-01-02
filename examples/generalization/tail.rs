//! Replay the rare losses in the confirmation panel and test a local guard.
use super::*;

fn learn(id: u64) -> Result<impl Fn(&Pilot) -> Result<[Skills<usize>; 3]>> {
    let (probability, visits) = if id.is_multiple_of(2) {
        (0.15, 8)
    } else {
        (1. / 3., 2)
    };
    let (demos, _) = transfer::history(14_000_000 + id * 100, 8, probability, visits)?;
    let pos: Vec<_> = demos.iter().filter(|p| p.gain > 0.).cloned().collect();
    let full = Skills::discover(&demos, [4])?;
    let lucky = Skills::discover(&pos, [4])?;
    Ok(move |pilot: &Pilot| {
        Ok([
            empty()?,
            pilot.fit(&pos, &lucky)?,
            pilot.fit(&demos, &full)?,
        ])
    })
}

#[test]
#[ignore = "replay the 13 archived losses at reset"]
fn diagnose() -> Result<()> {
    let model = arena(LAWS[1])?;
    println!();
    for (id, offset) in [(443, 10), (444, 1), (449, 4), (493, 6), (629, 8)] {
        let pilot = Pilot::observe(&model, 15_000_000 + id)?;
        let seed = 16_000_000 + id * 128 + offset;
        let root = model.start();
        let mut rng = Rng::new(seed);
        for _ in 0..root {
            rng.next_u64();
        }
        let search = rng.next_u64();
        for (menu, skills) in learn(id)?(&pilot)?.iter().enumerate() {
            if id == 443 && menu != 1 {
                continue;
            }
            let task = Task {
                skills,
                model: &model,
            };
            let state = task.root(root)?;
            assert_eq!(state.count(), 4);
            let baseline = task.search(&state, search, 96)?;
            let mut kept = baseline.outcome.clone();
            kept.policy
                .retain(|m| baseline.first[m.action].whole_falls == 0);
            let data = task.evidence(&state, search, 96, Mode::Adaptive)?;
            let chosen = compare(&task, seed, 96)?.choices.map(|row| row[root]);
            assert_eq!(chosen, [1, 1, 1, 2]);
            assert_eq!(
                outer(&state, kept.best().ok_or("unexpected fallback")?)?,
                chosen[2]
            );
            assert_eq!(outer(&state, data.choose(Mode::Adaptive)?)?, chosen[3]);
            for slot in 0..state.count() {
                let a = outer(&state, slot)?;
                let button = pilot
                    .actions
                    .iter()
                    .position(|&x| x == a)
                    .ok_or("bad button")?;
                let setup = &pilot.graph.edges[pilot.graph.reset][button];
                let v = baseline.first[slot];
                let w = data.vote.first[slot];
                let audit = &data.audits[slot];
                println!(
                    "replay,{id},{offset},{menu},{a},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                    setup.falls,
                    v.visits,
                    v.falls,
                    v.whole_falls,
                    audit.n,
                    audit.first,
                    audit.falls,
                    w.visits,
                    w.falls,
                    w.whole_falls,
                    baseline.discarded,
                    data.vote.discarded,
                    u8::from(kept.best().is_none()),
                    chosen[2],
                    chosen[3]
                );
            }
        }
    }
    Ok(())
}

// Convert anonymous counts at the adapter boundary. The gate only reads counts.
fn local_falls(pilot: &Pilot) -> [u32; LIVE] {
    let mut counts = [0; LIVE];
    for (&s, menu) in pilot.states.iter().zip(&pilot.graph.edges) {
        if s != GOAL {
            for action in menu {
                assert_eq!(action.count(), PILOTS);
                counts[s] = counts[s].max(action.falls);
            }
        }
    }
    counts
}

fn probe(errors: u32, cap: usize, worst: u32) -> bool {
    errors > if cap == 96 { 18 } else { 0 } || 2 * worst >= PILOTS
}

#[test]
fn a_local_majority_including_ties_triggers_probes() {
    for (cap, limit) in [(96, 18), (768, 0)] {
        assert!(!probe(limit, cap, 3));
        assert!(probe(limit, cap, 4));
        assert!(probe(limit + 1, cap, 0));
    }
}

fn score(
    out: &mut impl Write,
    task: &Task<'_>,
    policy: &Policy,
    choices: &[usize; LIVE],
) -> Result<()> {
    let (average, reset) = policy.value(task.model, choices, LIMIT)?;
    for a in choices {
        write!(out, "{a}")?;
    }
    writeln!(
        out,
        ",{:.9},{:.9},{:.9},{:.9},{:.9},{:.9}",
        average.reward, average.goal, average.failed, reset.reward, reset.goal, reset.failed
    )?;
    Ok(())
}

fn sample(id: u64, out: &mut impl Write) -> Result<()> {
    let fit = learn(id)?;
    for (law, p) in LAWS.into_iter().enumerate() {
        let model = arena(p)?;
        let pilot = Pilot::observe(&model, 15_000_000 + id)?;
        let errors = pilot.graph.disagreements();
        let falls = local_falls(&pilot);
        write!(out, "tail,pilot,{id},{law},{errors},")?;
        for n in falls {
            write!(out, "{n}")?;
        }
        writeln!(out)?;
        let menus = fit(&pilot)?;
        for (menu, skills) in menus.iter().enumerate() {
            if let Some(k) = menus[..menu].iter().position(|m| m == skills) {
                writeln!(out, "tail,same,{menu},{k}")?;
                continue;
            }
            let task = Task {
                skills,
                model: &model,
            };
            let policy = Policy::from_task(&task)?;
            write!(out, "tail,menu,{menu},{},", policy.start)?;
            for action in policy.inner {
                write!(out, "{}", action.map_or(Ok('-'), digit)?)?;
            }
            writeln!(out)?;
            for offset in 0..TRIALS {
                for cap in [96, 768] {
                    let revised = probe(errors, cap, 0);
                    let guard = falls.map(|n| probe(errors, cap, n));
                    let mut streams = Rng::new(16_000_000 + 128 * id + offset);
                    let mut adaptive = [0; LIVE];
                    let mut whole = [0; LIVE];
                    write!(out, "tail,adaptive,{offset},{cap},")?;
                    for s in 0..LIVE {
                        let state = task.root(s)?;
                        let seed = streams.next_u64();
                        let data = task.evidence(&state, seed, cap, Mode::Adaptive)?;
                        adaptive[s] = outer(&state, data.choose(Mode::Adaptive)?)?;
                        write!(out, "{},", data.probes)?;
                        if !revised {
                            let mut vote = task.search(&state, seed, cap)?;
                            let best = vote.outcome.best().ok_or("empty root")?;
                            vote.outcome
                                .policy
                                .retain(|m| vote.first[m.action].whole_falls == 0);
                            whole[s] = outer(&state, vote.outcome.best().unwrap_or(best))?;
                        }
                    }
                    score(out, &task, &policy, &adaptive)?;
                    // All three policies coincide when the revised rule uses probes.
                    if !revised {
                        write!(out, "tail,whole,")?;
                        score(out, &task, &policy, &whole)?;
                        let guarded =
                            std::array::from_fn(|s| if guard[s] { adaptive[s] } else { whole[s] });
                        if guarded != whole && guarded != adaptive {
                            write!(out, "tail,guard,")?;
                            score(out, &task, &policy, &guarded)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "sample local spending from the same calibration draws"]
fn collect() -> Result<()> {
    let id: u64 = std::env::var("ARBOLEARN_HISTORY")
        .unwrap_or_else(|_| "0".to_string())
        .parse()?;
    if id >= 10000 {
        return Err("history out of range".into());
    }
    let mut rows = vec![b'\n'];
    sample(id, &mut rows)?;
    print!("{}", std::str::from_utf8(&rows)?);
    Ok(())
}

#[path = "escape.rs"]
mod escape;
