//! Relearn a skill from a different episode history and compare its transfer
//! under five slip laws. Fit the correspondence before any test searches.
use super::*;
use arbolearn::rl::mdp::Branch;

#[path = "correspondence.rs"]
mod correspondence;
use correspondence::Pilot;

const LIVE: usize = 37;
const GOAL: usize = 47;
const PILOTS: u32 = 8;
const SUCCESS: [f64; 5] = [1., 0.99, 0.9, 0.7, 1. / 3.];

fn empty() -> Result<Skills<usize>> {
    Ok(Skills::discover(&[], [4])?)
}

// Build each perturbed law from the deterministic environment. Only the test
// harness sees the probabilities. The transfer procedure calls sample().
fn arena(success: f64) -> Result<Mdp> {
    let base = CliffWalking::default().model()?;
    let side = (1. - success) * 0.5;
    let mut states = vec![vec![Vec::new(); 4]; 48];
    for (s, row) in states.iter_mut().enumerate().take(LIVE) {
        for (a, edges) in row.iter_mut().enumerate() {
            for (dir, p) in [((a + 3) % 4, side), (a, success), ((a + 1) % 4, side)] {
                if p > 0. {
                    let b = base
                        .outcomes(s, dir)
                        .and_then(|e| e.first())
                        .ok_or("primitive")?;
                    edges.push(Branch::new(p, b.next, b.reward));
                }
            }
        }
    }
    Ok(Mdp::new(36, states)?)
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Value {
    reward: f64,
    goal: f64,
    failed: f64,
}

impl Value {
    fn add(&mut self, p: f64, row: Value) {
        self.reward += p * row.reward;
        self.goal += p * row.goal;
        self.failed += p * row.failed;
    }
}

// The outer policy picks physical directions or option 4. Once started,
// control stays with the option until a missing key, a goal or the cap.
struct Policy {
    start: u64,
    inner: [Option<usize>; LIVE],
}

impl Policy {
    fn from_task(task: &Task<'_>) -> Result<Self> {
        let mut policy = Self {
            start: 0,
            inner: [None; LIVE],
        };
        for (s, a) in policy.inner.iter_mut().enumerate() {
            let state = task.root(s)?;
            if state.actions.contains(&4) {
                policy.start |= 1 << s;
            }
            if let Some(skill) = task.skills.entries().first()
                && !skill.goals.contains(&state.state)
            {
                *a = skill.policy.get(&state.state).map(|&command| 3 - command);
            }
        }
        Ok(policy)
    }

    fn value(&self, mdp: &Mdp, outer: &[usize; LIVE], horizon: usize) -> Result<(Value, Value)> {
        let mut previous = [[Value::default(); LIVE]; COMMAND_LIMIT];
        let mut next = previous;
        let active = if outer.contains(&4) { COMMAND_LIMIT } else { 1 };
        let mut slots = [0; LIVE];
        for s in 0..LIVE {
            slots[s] = if outer[s] == 4 {
                if self.start & (1 << s) == 0 {
                    return Err("illegal initiation".into());
                }
                self.inner[s].ok_or("missing command")?
            } else {
                outer[s]
            };
        }
        for _ in 0..horizon {
            for (age, row) in next.iter_mut().enumerate().take(active) {
                for (s, total) in row.iter_mut().enumerate() {
                    if age > 0 && self.inner[s].is_none() {
                        continue;
                    }
                    let (a, continuing) = if age > 0 {
                        (self.inner[s].unwrap(), true)
                    } else {
                        (slots[s], outer[s] == 4)
                    };
                    *total = Value::default();
                    for edge in mdp.outcomes(s, a).ok_or("unknown action")? {
                        let t = edge.next;
                        let mut v = if t == GOAL {
                            Value {
                                goal: 1.,
                                ..Value::default()
                            }
                        } else if continuing && age + 1 < COMMAND_LIMIT && self.inner[t].is_some() {
                            previous[age + 1][t]
                        } else {
                            previous[0][t]
                        };
                        v.reward += edge.reward;
                        if edge.reward <= -100. {
                            v.failed = 1.;
                        }
                        total.add(edge.probability, v);
                    }
                }
            }
            std::mem::swap(&mut previous, &mut next);
        }
        let mut average = Value::default();
        for &v in &previous[0] {
            average.add(1. / LIVE as f64, v);
        }
        Ok((average, previous[0][36]))
    }
}

fn outer(state: &State, slot: usize) -> Result<usize> {
    let command = state.action(slot).ok_or("invalid action slot")?;
    Ok(if command == 4 { 4 } else { 3 - command })
}

fn trial(task: &Task<'_>, seed: u64, cap: usize) -> Result<([[usize; LIVE]; 4], [usize; 4])> {
    let mut streams = Rng::new(seed);
    let mut choices = [[0; LIVE]; 4];
    let mut probes = [0; 4];
    for s in 0..LIVE {
        let state = task.root(s)?;
        let search = streams.next_u64();
        let baseline = task.search(&state, search, cap)?;
        let best = baseline.outcome.best().ok_or("empty root")?;
        choices[0][s] = outer(&state, best)?;
        let mut veto = baseline.outcome;
        veto.policy.retain(|m| baseline.first[m.action].falls == 0);
        choices[1][s] = outer(&state, veto.best().unwrap_or(best))?;
        for (index, mode) in [(2, Mode::Uniform), (3, Mode::Adaptive)] {
            let data = task.evidence(&state, search, cap, mode)?;
            probes[index] += data.probes;
            choices[index][s] = outer(&state, data.choose(mode)?)?;
        }
    }
    Ok((choices, probes))
}

fn collect_history(id: u64, count: u64, out: &mut impl Write) -> Result<()> {
    let (source, visits) = if id.is_multiple_of(2) {
        (0.9, 16)
    } else {
        (0.55, 4)
    };
    let (demos, work) = transfer::history(11_000_000 + id * 100, 8, source, visits)?;
    let manual = Skills::discover(&demos, [4])?;
    let successes = demos.iter().filter(|p| p.gain > 0.).count();
    writeln!(
        out,
        "shift,source,{id},{source},{visits},{},{successes},{},{}",
        demos.len(),
        work.initial_rows,
        work.recurrent_rows
    )?;
    let blank = empty()?;
    for (law, success) in SUCCESS.into_iter().enumerate() {
        let model = arena(success)?;
        let pilot = Pilot::observe(&model, 12_000_000 + id)?;
        let learned = pilot.fit(&demos, &manual)?;
        let blind = pilot.identity(&demos)?;
        for (method, skills) in [
            ("none", &blank),
            ("manual", &manual),
            ("identity", &blind),
            ("learned", &learned),
        ] {
            let task = Task {
                skills,
                model: &model,
            };
            let policy = Policy::from_task(&task)?;
            write!(out, "shift,menu,{id},{law},{method},{},", policy.start)?;
            for action in policy.inner {
                write!(out, "{}", action.map_or(Ok('-'), digit)?)?;
            }
            writeln!(out)?;
            for i in 0..count {
                let seed = 13_000_000 + id * 128 + i;
                for cap in [96, 768] {
                    let (choices, probes) = trial(&task, seed, cap)?;
                    for (kind, outer) in choices.iter().enumerate() {
                        let (mean, reset) = policy.value(&model, outer, LIMIT)?;
                        write!(out, "shift,row,{i},{cap},{kind},{},", probes[kind])?;
                        for &a in outer {
                            write!(out, "{}", if a == 4 { '4' } else { digit(a)? })?;
                        }
                        writeln!(
                            out,
                            ",{:.9},{:.9},{:.9},{:.9},{:.9},{:.9}",
                            mean.reward,
                            mean.goal,
                            mean.failed,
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
#[ignore = "refit source skills and repeat the five target laws"]
fn collect() -> Result<()> {
    let id = std::env::var("ARBOLEARN_HISTORY")
        .unwrap_or_else(|_| "0".to_string())
        .parse::<u64>()?;
    let count = std::env::var("ARBOLEARN_REPEATS")
        .unwrap_or_else(|_| "1".to_string())
        .parse::<u64>()?;
    if id >= 10000 || !(1..=128).contains(&count) {
        return Err("invalid history range".into());
    }
    let mut out = vec![b'\n'];
    collect_history(id, count, &mut out)?;
    print!("{}", std::str::from_utf8(&out)?);
    Ok(())
}

#[test]
fn the_old_corridor_law_and_its_late_fall_are_preserved() -> Result<()> {
    let model = arena(1. / 3.)?;
    let (skills, ..) = transfer::discover()?;
    let policy = Policy::from_task(&Task {
        skills: &skills,
        model: &model,
    })?;
    assert_eq!(policy.start, ((1 << 10) - 1) << 24);
    assert!(policy.inner[24..=34].iter().all(|&a| a == Some(1)));
    // Physical left is safe at reset. Physical up can also slip right
    // after the first command returns to reset, adding another 1/9.
    for (fallback, extra) in [(3, 1. / 9.), (0, 2. / 9.)] {
        let mut choices = [fallback; LIVE];
        choices[24] = 4;
        let (avg, _) = policy.value(&model, &choices, 2)?;
        let (base, _) = policy.value(&model, &[fallback; LIVE], 2)?;
        assert!(((avg.failed - base.failed) * LIVE as f64 - extra).abs() < 1e-10);
    }
    let (_, looping) = policy.value(&model, &[2; LIVE], 64)?;
    assert!((looping.reward + 2176.).abs() < 1e-8);
    assert!((looping.failed - (1. - (2. / 3_f64).powi(64))).abs() < 1e-10);
    Ok(())
}
