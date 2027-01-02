//! Check discovery after failed attempts and budget allocation from preflight data.
use super::*;

#[test]
#[ignore = "measure the range of source evidence before matching a target"]
fn source_pilot() -> Result<()> {
    println!();
    for (probability, visits) in [
        (0.9, 1),
        (0.45, 2),
        (0.35, 4),
        (0.25, 4),
        (0.2, 8),
        (0.15, 8),
        (1. / 3., 2),
        (0.4, 1),
    ] {
        for id in 0..16 {
            let (demos, ..) = transfer::history(14_000_000 + id * 100, 8, probability, visits)?;
            let pos = demos
                .iter()
                .filter(|p| p.gain > 0.)
                .cloned()
                .collect::<Vec<_>>();
            let all = Skills::discover(&demos, [4])?;
            let lucky = Skills::discover(&pos, [4])?;
            let starts =
                |skills: &Skills<usize>| skills.entries().first().map_or(0, |s| s.starts.len());
            println!(
                "history,{probability},{visits},{id},{},{},{},{}",
                pos.len(),
                starts(&all),
                starts(&lucky),
                all.entries() == lucky.entries()
            );
        }
    }
    Ok(())
}

const LAWS: [f64; 7] = [1., 0.99, 0.97, 0.95, 0.9, 0.7, 1. / 3.];
const FIT_DRAWS: u32 = LIVE as u32 * 4 * PILOTS;
const TRIALS: u64 = 12;

impl Graph {
    fn disagreements(&self) -> u32 {
        self.edges
            .iter()
            .flatten()
            .map(|a| {
                // Treat a fall as a distinct observed outcome even at reset.
                let mode = a.next.values().copied().max().unwrap_or(0).max(a.falls);
                a.count() - mode
            })
            .sum()
    }
}

// At low disagreement read the longest completed UCT prefix, checking the
// entire command on each visit. In other cases pay for separate risk probes.
fn choose_probes(disagreements: u32) -> bool {
    disagreements * 32 > FIT_DRAWS
}

struct Readouts {
    choices: [[usize; LIVE]; 4],
    probes: usize,
}

fn compare(task: &Task<'_>, seed: u64, cap: usize) -> Result<Readouts> {
    let mut streams = Rng::new(seed);
    let mut choices = [[0; LIVE]; 4];
    let mut probes = 0;
    for s in 0..LIVE {
        let state = task.root(s)?;
        let search = streams.next_u64();
        let baseline = task.search(&state, search, cap)?;
        let best = baseline.outcome.best().ok_or("empty root")?;
        choices[0][s] = outer(&state, best)?;
        for (kind, whole) in [(1, false), (2, true)] {
            let mut veto = baseline.outcome.clone();
            veto.policy.retain(|m| {
                let v = baseline.first[m.action];
                if whole {
                    v.whole_falls == 0
                } else {
                    v.falls == 0
                }
            });
            choices[kind][s] = outer(&state, veto.best().unwrap_or(best))?;
        }
        let data = task.evidence(&state, search, cap, Mode::Adaptive)?;
        probes += data.probes;
        choices[3][s] = outer(&state, data.choose(Mode::Adaptive)?)?;
    }
    Ok(Readouts { choices, probes })
}

fn inspect(id: u64, out: &mut impl Write) -> Result<()> {
    let (probability, visits) = if id.is_multiple_of(2) {
        (0.15, 8)
    } else {
        (1. / 3., 2)
    };
    let (demos, work) = transfer::history(14_000_000 + id * 100, 8, probability, visits)?;
    let pos: Vec<_> = demos.iter().filter(|p| p.gain > 0.).cloned().collect();
    let full = Skills::discover(&demos, [4])?;
    let lucky = Skills::discover(&pos, [4])?;
    let count = |library: &Skills<usize>| library.entries().first().map_or(0, |s| s.starts.len());
    writeln!(
        out,
        "refit,source,{id},{visits},{},{},{},{},{},{}",
        demos.len(),
        pos.len(),
        work.initial_rows,
        work.recurrent_rows,
        count(&full),
        count(&lucky)
    )?;
    for (law, p) in LAWS.into_iter().enumerate() {
        let model = arena(p)?;
        let pilot = Pilot::observe(&model, 15_000_000 + id)?;
        let errors = pilot.graph.disagreements();
        let separate = choose_probes(errors);
        writeln!(
            out,
            "refit,pilot,{id},{law},{errors},{}",
            u8::from(separate)
        )?;
        let menus = [
            empty()?,
            pilot.fit(&pos, &lucky)?,
            pilot.fit(&demos, &full)?,
        ];
        for (menu, skills) in menus.iter().enumerate() {
            // Identical libraries would give identical rows with paired seeds.
            if let Some(k) = menus[..menu].iter().position(|m| m == skills) {
                writeln!(out, "refit,same,{menu},{k}")?;
                continue;
            }
            let task = Task {
                skills,
                model: &model,
            };
            let policy = Policy::from_task(&task)?;
            write!(out, "refit,menu,{menu},{},", policy.start)?;
            for action in policy.inner {
                write!(out, "{}", action.map_or(Ok('-'), digit)?)?;
            }
            writeln!(out)?;
            for i in 0..TRIALS {
                for cap in [96, 768] {
                    let data = compare(&task, 16_000_000 + 128 * id + i, cap)?;
                    for (kind, choice) in data.choices.iter().enumerate() {
                        let (average, reset) = policy.value(&model, choice, LIMIT)?;
                        let cost = if kind == 3 { data.probes } else { 0 };
                        write!(out, "refit,row,{i},{cap},{kind},{cost},")?;
                        for &a in choice {
                            write!(out, "{a}")?;
                        }
                        writeln!(
                            out,
                            ",{:.9},{:.9},{:.9},{:.9},{:.9},{:.9}",
                            average.reward,
                            average.goal,
                            average.failed,
                            reset.reward,
                            reset.goal,
                            reset.failed
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn observed_variation_changes_the_budget_without_seeing_the_law() -> Result<()> {
    for (p, expected) in [(1., false), (0.99, false), (0.9, true), (1. / 3., true)] {
        let pilot = Pilot::observe(&arena(p)?, 15_000_000)?;
        let work = pilot
            .graph
            .edges
            .iter()
            .flatten()
            .map(Observed::count)
            .sum::<u32>();
        assert_eq!(work, FIT_DRAWS);
        assert_eq!(choose_probes(pilot.graph.disagreements()), expected);
    }
    assert!(!choose_probes(37));
    assert!(choose_probes(38));
    Ok(())
}

#[test]
#[ignore = "refit on mixed outcomes and choose whether to probe before UCT"]
fn collect() -> Result<()> {
    let id = std::env::var("ARBOLEARN_HISTORY")
        .unwrap_or_else(|_| "0".to_string())
        .parse::<u64>()?;
    if id >= 10000 {
        return Err("history out of range".into());
    }
    let mut rows = vec![b'\n'];
    inspect(id, &mut rows)?;
    print!("{}", std::str::from_utf8(&rows)?);
    Ok(())
}

#[path = "tail.rs"]
mod tail;
