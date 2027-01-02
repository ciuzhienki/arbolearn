//! Separate prediction and action errors from incomplete coverage at chance nodes.

#[path = "stochastic/_completion.rs"]
mod completion;

#[path = "stochastic/_diagnose.rs"]
mod diagnose;

use arbolearn::model::ActionBreakdown;
use arbolearn::rl::{
    Discrete,
    mdp::{Branch, Mdp},
    planning::{FiniteModel, Planner},
};
use arbolearn::rng::Rng;
use arbolearn::root::{Branch as Score, Rule};
use arbolearn::search::Noise;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Debug)]
struct Decision {
    action: usize,
    rows: Vec<ActionBreakdown<usize>>,
    // Removing the chance component measured against the frozen critic applies centering on these same visits.
    fixed: Vec<f64>,
}

fn run(
    model: &FiniteModel,
    reference: &FiniteModel,
    roots: &[Discrete<usize, usize>],
    visits: u32,
) -> Result<Vec<Decision>> {
    let mut planner = Planner::new(model, visits);
    planner.spec.noise = Noise::Zero;
    planner
        .recurrent()
        .inspect(roots.iter().map(|s| (123, s)), |s, tree| -> Result<_> {
            let rows = reference.explain(s.state, &tree)?;
            if rows.len() != s.actions.len() || rows.iter().any(|r| r.max_residual > 1e-10) {
                return Err("missing action or inconsistent backup".into());
            }
            let action = tree.played_action().ok_or("missing recommendation")?;
            let mut fixed = Vec::with_capacity(rows.len());
            for (r, initial) in rows.iter().zip(model.explain(s.state, &tree)?) {
                if initial.max_residual > 1e-10
                    || initial.action != r.action
                    || initial.predictions.abs() > 1e-10
                {
                    return Err("inconsistent frozen reference".into());
                }
                fixed.push(r.q - initial.chance);
            }
            Ok(Decision {
                action,
                rows,
                fixed,
            })
        })?
        .into_iter()
        .collect()
}

fn example() -> Result<()> {
    // The afterstate knows the whole distribution. Its mean is 2. A sure reward of 1 is worse.
    let mdp = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(0.75, 1, -1.), Branch::new(0.25, 1, 11.)],
                vec![Branch::new(1., 1, 1.)],
            ],
            vec![vec![], vec![]],
        ],
    )?;
    let roots = [Discrete::new(0, [0, 1])];
    let raw = FiniteModel::new(&mdp, 1., None)?;
    let centered = raw.clone().center_chance()?;
    for visits in [2, 4, 6, 8, 16] {
        for (name, model) in [("raw", &raw), ("centered", &centered)] {
            let results = run(model, &raw, &roots, visits)?;
            let d = results.first().ok_or("missing decision")?;
            let r = d
                .rows
                .iter()
                .find(|r| r.action == 0)
                .ok_or("missing chance")?;
            println!(
                "visits={visits} method={name} branch_visits={} q={:.6} reference={:.6} predictions={:.6} choices={:.6} chance={:.6} recommended={}",
                r.visits, r.q, r.reference, r.predictions, r.choices, r.chance, d.action
            );
            assert_eq!((r.reference, r.predictions, r.choices), (2., 0., 0.));
            if name == "centered" || visits == 2 || visits == 16 {
                assert!(r.chance.abs() < 1e-12);
                assert_eq!(d.action, 0);
            } else if visits == 4 {
                assert_eq!((r.q, r.chance, d.action), (0.5, -1.5, 1));
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("--study") => study(5200),
        Some("--validation") => study(7300),
        Some("--complete") => completion::study(5200),
        Some("--complete-validation") => completion::study(7300),
        Some("--diagnose") => diagnose::report(5200),
        Some("--diagnose-validation") => diagnose::report(7300),
        None => example(),
        _ => Err("stochastic [--study|--validation|--complete|--complete-validation|--diagnose|--diagnose-validation]".into()),
    }
}

#[test]
fn partial_coverage_can_reverse_an_exact_decision() {
    example().unwrap();
}

const GAMMA: f64 = 0.9;
const STATES: usize = 16;
const ACTIONS: usize = 3;
const BUDGETS: [u32; 7] = [3, 6, 12, 24, 48, 96, 384];

fn random_model(seed: u64, width: usize) -> Result<Mdp> {
    let mut rng = Rng::new(seed);
    let mut rows = Vec::with_capacity(STATES);
    for _ in 0..STATES {
        let mut actions = Vec::with_capacity(ACTIONS);
        for _ in 0..ACTIONS {
            let mut outcomes = Vec::with_capacity(width);
            for _ in 0..width {
                let next = rng.index(STATES).ok_or("empty state set")?;
                outcomes.push(Branch::new(rng.open01(), next, 4. * rng.open01() - 2.));
            }
            let mass: f64 = outcomes.iter().map(|b| b.probability).sum();
            for outcome in &mut outcomes {
                outcome.probability /= mass;
            }
            actions.push(outcomes);
        }
        rows.push(actions);
    }
    Ok(Mdp::new(0, rows)?)
}

#[derive(Default)]
struct Totals {
    first: f64,
    episode: f64,
    chance: f64,
    ranking: [f64; 6],
}

impl Totals {
    fn add(&mut self, task: &Mdp, optimal: f64, decisions: &[Decision]) -> Result<f64> {
        let mut policy = Vec::with_capacity(decisions.len());
        let mut reference = 0.;
        for d in decisions {
            policy.push(Some(d.action));
            let chosen = d
                .rows
                .iter()
                .find(|r| r.action == d.action)
                .ok_or("missing move")?;
            reference += chosen.reference;
            for (index, total) in self.ranking.iter_mut().enumerate() {
                let scores = d.rows.iter().zip(&d.fixed).map(|(r, &fixed)| {
                    let q = match index {
                        0 => r.q,
                        1 => fixed,
                        2 => r.q - r.chance,
                        3 => r.q - r.choices,
                        4 => r.q - r.predictions,
                        _ => r.greedy,
                    };
                    Score::new(r.reference, q)
                });
                let best = Rule::GREEDY.targets(0, scores)?;
                *total +=
                    (optimal - best.policy.iter().map(|(q, p)| q * p).sum::<f64>()) / STATES as f64;
            }
            self.chance +=
                d.rows.iter().map(|r| r.chance.abs()).sum::<f64>() / (ACTIONS * STATES) as f64;
        }
        self.first += optimal - reference / STATES as f64;
        let values = task.evaluate_policy(&policy, GAMMA, 256)?;
        let loss = optimal - values.iter().sum::<f64>() / STATES as f64;
        self.episode += loss;
        Ok(loss)
    }
}

#[derive(Default)]
struct Metrics {
    games: u32,
    raw: Totals,
    centered: Totals,
    squared: f64,
    wins: u32,
    losses: u32,
}

impl Metrics {
    fn record(
        &mut self,
        task: &Mdp,
        optimal: f64,
        [raw, centered]: &[Vec<Decision>; 2],
    ) -> Result<()> {
        let improvement =
            self.raw.add(task, optimal, raw)? - self.centered.add(task, optimal, centered)?;
        self.wins += u32::from(improvement > 1e-10);
        self.losses += u32::from(improvement < -1e-10);
        self.squared += improvement * improvement;
        self.games += 1;
        Ok(())
    }

    fn report(&self, width: usize, source: &str, visits: u32) {
        let n = f64::from(self.games);
        let delta = (self.raw.episode - self.centered.episode) / n;
        let se = ((self.squared / n - delta * delta).max(0.) / (n - 1.)).sqrt();
        println!(
            "outcomes={width} source={source} visits={visits} first={:.7}/{:.7} policy={:.7}/{:.7} improvement={delta:.7} se={se:.7} better={} worse={} abs_chance={:.7}/{:.7}",
            self.raw.first / n,
            self.centered.first / n,
            self.raw.episode / n,
            self.centered.episode / n,
            self.wins,
            self.losses,
            self.raw.chance / n,
            self.centered.chance / n
        );
        for (kind, totals) in [("raw", &self.raw), ("centered", &self.centered)] {
            let [q, fixed, chance, choices, predictions, greedy] = totals.ranking.map(|v| v / n);
            println!(
                "rank={kind} q={q:.7} fixed={fixed:.7} no_chance={chance:.7} no_choices={choices:.7} no_predictions={predictions:.7} greedy={greedy:.7}"
            );
        }
    }
}

fn roots() -> Vec<Discrete<usize, usize>> {
    (0..STATES)
        .map(|s| Discrete::new(s, (0..ACTIONS).collect::<Vec<_>>()))
        .collect()
}

fn predictions(task: &Mdp, source: &str, seed: u64, values: &[f64]) -> Result<FiniteModel> {
    let noisy;
    let input = match source {
        "zero" => None,
        "exact" => Some(values),
        "noisy" => {
            let mut noise = Rng::new(10_000 + seed);
            noisy = values
                .iter()
                .map(|v| v + 2. * noise.open01() - 1.)
                .collect::<Vec<_>>();
            Some(noisy.as_slice())
        }
        _ => return Err("unknown prediction source".into()),
    };
    Ok(FiniteModel::new(task, GAMMA, input)?)
}

fn study(first_seed: u64) -> Result<()> {
    let states = roots();
    for width in [4, 16] {
        for source in ["zero", "noisy", "exact"] {
            let mut results = BUDGETS.map(|_| Metrics::default());
            for seed in first_seed..first_seed + 64 {
                let task = random_model(seed, width)?;
                let solution = task.value_iteration(GAMMA, 1e-12, 1024)?;
                assert!(solution.residual <= 1e-12);
                let values = &solution.values;
                let optimal = values.iter().sum::<f64>() / STATES as f64;
                let reference = FiniteModel::new(&task, GAMMA, Some(values))?;
                let raw = predictions(&task, source, seed, values)?;
                let centered = raw.clone().center_chance()?;
                for (visits, metric) in BUDGETS.into_iter().zip(&mut results) {
                    let pair = [
                        run(&raw, &reference, &states, visits)?,
                        run(&centered, &reference, &states, visits)?,
                    ];
                    if pair[1].iter().any(|decision| {
                        decision
                            .rows
                            .iter()
                            .zip(&decision.fixed)
                            .any(|(r, &fixed)| (r.q - fixed).abs() > 1e-10)
                    }) {
                        return Err("centered chance still changes the frozen estimate".into());
                    }
                    metric.record(&task, optimal, &pair)?;
                }
            }
            for (visits, metric) in BUDGETS.into_iter().zip(results) {
                metric.report(width, source, visits);
            }
        }
    }
    Ok(())
}
