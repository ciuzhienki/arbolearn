//! Fix training roots, policy labels, parameter initialization, order, and optimizer steps. Vary the value samples or only one part of the frozen evaluator.

use super::*;
use arbolearn::driver::{Evaluated, Evaluator};
use arbolearn::game::{Game, Utility};
use std::collections::HashMap;

type Output = Evaluated<Move, ZeroSum>;

#[derive(Clone, Copy, Debug)]
enum Source {
    Original,
    Children,
    Values,
    Priors,
    Saturated,
    Neutral,
    PlayerZero,
    Draws,
    ExactLosses,
    ExactOther,
    Exact,
}

struct Known {
    base: Output,
    paired: Output,
    exact: ZeroSum,
    loss: bool,
}

struct Probe {
    base: Frozen,
    paired: Frozen,
    roots: HashSet<Othello>,
    known: HashMap<Othello, Known>,
}

impl Probe {
    fn prepare(&mut self, batch: &[&Othello]) -> Result<()> {
        let missing = batch
            .iter()
            .copied()
            .filter(|s| !self.known.contains_key(s))
            .collect::<Vec<_>>();
        if missing.is_empty() {
            return Ok(());
        }
        let left = self.base.predict(&missing)?;
        let right = self.paired.predict(&missing)?;
        for ((&state, base), paired) in missing.into_iter().zip(left).zip(right) {
            if base.actions != paired.actions {
                return Err("unaligned actions".into());
            }
            let (exact, loss) = if let Some(value) = state.outcome() {
                (value, false)
            } else {
                let v = solver::Solver::new()
                    .values(&state)
                    .into_iter()
                    .map(|(_, v)| v)
                    .max()
                    .ok_or("no exact value")?;
                let sign = if state.to_move() == 0 { 1. } else { -1. };
                (ZeroSum(sign * f64::from(v)), v < 0)
            };
            self.known.insert(
                state,
                Known {
                    base,
                    paired,
                    exact,
                    loss,
                },
            );
        }
        Ok(())
    }

    fn output(&self, state: &Othello, source: Source) -> Option<Output> {
        let row = self.known.get(state)?;
        let mut result = match source {
            Source::Children | Source::Priors => row.paired.clone(),
            _ => row.base.clone(),
        };
        result.value = match source {
            Source::Children | Source::Values => row.paired.value,
            Source::Original | Source::Priors | Source::Draws => row.base.value,
            // Keep the original root estimate even when a diagnostic uses the solver in the interior.
            _ if self.roots.contains(state) => row.base.value,
            _ if state.outcome().is_some() => row.exact,
            Source::Saturated => ZeroSum(if state.to_move() == 0 { 1. } else { -1. }),
            Source::Neutral => ZeroSum(0.),
            Source::PlayerZero => ZeroSum(1.),
            Source::ExactLosses if !row.loss => row.base.value,
            Source::ExactOther if row.loss => row.base.value,
            _ => row.exact,
        };
        Some(result)
    }
}

struct Override<'a>(&'a mut Probe, Source);
impl Evaluator<Othello> for Override<'_> {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Output>) {
        if let Err(e) = self.0.prepare(batch) {
            eprintln!("Evaluation failed {e}");
            return;
        }
        out.extend(
            batch
                .iter()
                .filter_map(|state| self.0.output(state, self.1)),
        );
    }
}

// Change the information returned at a terminal while keeping the state, player, and graph identity. Always score choices against the original solver.
#[derive(Clone)]
struct Draw(Othello);

impl Game for Draw {
    type Utility = ZeroSum;
    type Action = Move;
    fn to_move(&self) -> u8 {
        self.0.to_move()
    }
    fn play(&mut self, a: Move) {
        self.0.play(a);
    }
    fn legal_actions(&self, actions: &mut Vec<Move>) {
        self.0.legal_actions(actions);
    }
    fn key(&self) -> Option<u128> {
        self.0.key()
    }
    fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
        self.0.utility_range()
    }
    fn outcome(&self) -> Option<ZeroSum> {
        self.0.is_over().then_some(ZeroSum(0.))
    }
}

impl Evaluator<Draw> for Override<'_> {
    fn evaluate(&mut self, batch: &[&Draw], out: &mut Vec<Output>) {
        let states = batch.iter().map(|s| &s.0).collect::<Vec<_>>();
        self.evaluate(&states, out);
    }
}

pub(super) fn children(cases: &[Case]) -> Result<Vec<(Othello, ZeroSum)>> {
    cases
        .iter()
        .flat_map(|case| (0..case.outcomes.len()).map(|i| case.child(i)))
        .collect()
}

fn hist(seed: u64, name: &str, cases: &[Case], next: &[(Othello, ZeroSum)]) {
    let roots = cases.iter().map(|c| c.best).collect::<Vec<_>>();
    let child = next
        .iter()
        .map(|(s, v)| v.of(s.to_move()) as i32)
        .collect::<Vec<_>>();
    let counts = |scores: &[i32]| [-1, 0, 1].map(|i| scores.iter().filter(|&&v| v == i).count());
    println!(
        "Labels, {seed}, {name}, {:?}, {:?}",
        counts(&roots),
        counts(&child)
    );
}

fn calibrate(seed: u64, probe: &mut Probe, next: &[(Othello, ZeroSum)]) -> Result<()> {
    for chunk in next.chunks(128) {
        probe.prepare(&chunk.iter().map(|(s, _)| s).collect::<Vec<_>>())?;
    }
    for outcome in [-1, 0, 1] {
        let mut n = 0;
        let mut original = 0.;
        let mut paired = 0.;
        for (s, v) in next {
            let row = probe.known.get(s).ok_or("missing value")?;
            if row.exact != *v || probe.roots.contains(s) {
                return Err("bad child label or overlapping evaluation roots".into());
            }
            if v.of(s.to_move()) == f64::from(outcome) {
                original += row.base.value.of(s.to_move());
                paired += row.paired.value.of(s.to_move());
                n += 1;
            }
        }
        if n > 0 {
            println!(
                "Estimate, {seed}, {outcome}, {n}, {:.6}, {:.6}",
                original / f64::from(n),
                paired / f64::from(n)
            );
        }
    }
    Ok(())
}

// The model sees own and opposing discs. Ignore color and passes, and treat rotations and reflections as the same observation across splits.
pub(super) fn observation(state: Othello) -> (u64, u64) {
    symmetry::canonical(state)
}

pub(super) fn distinct(cases: &[Case]) -> Result<()> {
    let mut roots = HashSet::new();
    for (i, case) in cases.iter().enumerate() {
        if !roots.insert(observation(case.root.state)) {
            return Err(format!("repeated or symmetric observation at position {i}").into());
        }
    }
    Ok(())
}

type Children = Vec<(Othello, ZeroSum)>;
pub(super) fn check_split(training: &[Case], test: &[Case]) -> Result<(Children, Children)> {
    let train_children = children(training)?;
    let test_children = children(test)?;
    let used = training
        .iter()
        .map(|c| c.root.state)
        .chain(train_children.iter().map(|(s, _)| *s))
        .map(observation)
        .collect::<HashSet<_>>();
    if test
        .iter()
        .any(|c| used.contains(&observation(c.root.state)))
        || test_children
            .iter()
            .any(|(s, _)| used.contains(&observation(*s)))
    {
        return Err("overlapping training and test positions".into());
    }
    Ok((train_children, test_children))
}

pub(super) fn run(seed: u64, init: u64, detailed: bool) -> Result<()> {
    let device = default_device();
    let cases = dataset(640, seed)?;
    let (training, test) = cases.split_at(512);
    let (train_children, test_children) = check_split(training, test)?;
    hist(seed, "train", training, &train_children);
    hist(seed, "test", test, &test_children);
    let fit = |paired| -> Result<_> {
        let model = ResidualNet::new(config(16, 1), &device, init)?;
        let mut agent = PolicyValue::for_mover(model, Planes, &device, 0.002)?;
        train(&mut agent, training, 4, paired)?;
        Ok(agent.evaluator())
    };
    let mut probe = Probe {
        base: fit(false)?,
        paired: fit(true)?,
        roots: test.iter().map(|c| c.root.state).collect(),
        known: HashMap::new(),
    };
    calibrate(seed, &mut probe, &test_children)?;
    let masked = test
        .iter()
        .map(|c| Discrete::new(Draw(c.root.state), c.root.actions.clone()))
        .collect::<Vec<_>>();
    let mut original = HashMap::new();
    use Source::*;
    for source in [
        Original,
        Children,
        Values,
        Priors,
        Saturated,
        Neutral,
        PlayerZero,
        Draws,
        ExactLosses,
        ExactOther,
        Exact,
    ] {
        let mut previous = Vec::new();
        for visits in [0, 8, 32, 128] {
            if !detailed
                && visits == 128
                && !matches!(
                    source,
                    Original | Children | Draws | Neutral | Saturated | PlayerZero
                )
            {
                continue;
            }
            let mut policy = Planner::new(Override(&mut probe, source), visits);
            policy.spec.noise = Noise::Zero;
            let decisions = if matches!(source, Draws) {
                reanalyze(
                    &mut policy,
                    masked.iter().enumerate().map(|(i, s)| (i as u64, s)),
                )?
            } else {
                reanalyze(
                    &mut policy,
                    test.iter().enumerate().map(|(i, c)| (i as u64, &c.root)),
                )?
            };
            if decisions.len() != test.len() {
                return Err("incomplete recommendations".into());
            }
            let actions = decisions.iter().map(|d| d.action).collect::<Vec<_>>();
            if matches!(source, Original) {
                original.insert(visits, actions);
            } else {
                let base = original.get(&visits).ok_or("missing baseline")?;
                let changed = base.iter().zip(&actions).filter(|(a, b)| a != b).count();
                println!("Changed, {seed}, {source:?}, {visits}, {changed}");
            }
            let mut regrets = Vec::new();
            for (case, choice) in test.iter().zip(decisions) {
                let (_, payoff) = case
                    .outcomes
                    .iter()
                    .find(|(a, _)| *a == choice.action)
                    .ok_or("illegal choice")?;
                regrets.push(case.best - payoff);
            }
            let hits = regrets.iter().filter(|&&r| r == 0).count();
            let mean = f64::from(regrets.iter().sum::<i32>()) / test.len() as f64;
            let lost = previous
                .iter()
                .zip(&regrets)
                .filter(|(a, b)| **a == 0 && **b > 0)
                .count();
            let gained = previous
                .iter()
                .zip(&regrets)
                .filter(|(a, b)| **a > 0 && **b == 0)
                .count();
            println!("Moves, {seed}, {source:?}, {visits}, {hits}, {mean:.8}, {lost}, {gained}");
            previous = regrets;
        }
    }
    Ok(())
}

#[test]
fn encoded_split_ignores_color_and_dihedral_orientation() {
    let a = Othello::from_parts(1 << 8, 1 << 11, 0, 0);
    let b = Othello::from_parts(1 << 6, 1 << 30, 1, 1);
    assert_eq!(observation(a), observation(b));
    let b = Othello::from_parts(1 << 5, 1 << 30, 1, 1);
    assert_ne!(observation(a), observation(b));
}
