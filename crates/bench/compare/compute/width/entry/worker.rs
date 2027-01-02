//! Replay the third-candidate screen without machine-specific timing columns.

use arbolearn::{
    model::{self, ModelSearch, Prediction},
    rl::{
        Discrete,
        mdp::{Branch, Mdp},
        planning::{FiniteModel, Measured, Model},
    },
    rng::Rng,
    search::{Config, Noise, RootPolicy, Spec},
};
use std::io::{self, BufRead};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
include!(env!("ENTRY_TASK"));
const N: usize = 24;
const GROUP: usize = 8;

// Docks 0..8 dispatch to hubs 8..32. A delayed shipment uses the next hub. Four service options return cargo.
fn transit(rng: &mut Rng) -> Result<Mdp> {
    let mut states = Vec::new();
    for dock in 0..GROUP {
        let mut actions = Vec::new();
        for route in 0..N {
            let p = 0.2 + 0.6 * rng.open01();
            let fare = ((7 * dock + 11 * route) % 13) as f64 / 40.;
            actions.push(vec![
                Branch::new(p, GROUP + route, fare),
                Branch::new(1. - p, GROUP + (route + 1) % N, fare - 0.4),
            ]);
        }
        states.push(actions);
    }
    for hub in 0..N {
        let mut actions = Vec::new();
        for service in 0..4 {
            let p = 0.2 + 0.6 * rng.open01();
            let dock = (hub + service) % GROUP;
            actions.push(vec![
                Branch::new(p, dock, 1.),
                Branch::new(1. - p, (dock + 1) % GROUP, 0.),
            ]);
        }
        actions.resize_with(N, Vec::new);
        states.push(actions);
    }
    Ok(Mdp::new(0, states)?)
}

fn pooled(parts: [&Mdp; 3]) -> Result<Mdp> {
    let mut rows = Vec::new();
    for s in 0..parts[0].states() {
        let mut actions = Vec::new();
        for a in 0..N {
            let mut outcomes = Vec::<Branch>::new();
            for part in parts {
                if let Some(edges) = part.outcomes(s, a) {
                    for e in edges {
                        if let Some(old) = outcomes
                            .iter_mut()
                            .find(|x| x.next == e.next && x.reward == e.reward)
                        {
                            old.probability += e.probability;
                        } else {
                            outcomes.push(*e);
                        }
                    }
                }
            }
            for o in &mut outcomes {
                o.probability /= 3.;
            }
            actions.push(outcomes);
        }
        rows.push(actions);
    }
    Ok(Mdp::new(0, rows)?)
}

// At least 20 available means every possible sale reveals demand.
fn common_demand(parts: [&Mdp; 3]) -> Result<Mdp> {
    let mut rates = [0.; 3];
    for part in parts {
        for s in 0..N {
            for a in 0..N {
                let available = (s + a).min(N - 1);
                if available < 20 {
                    continue;
                }
                for e in part.outcomes(s, a).unwrap() {
                    let sold = available - e.next;
                    rates[[4, 11, 20].iter().position(|v| *v == sold).unwrap()] += e.probability;
                }
            }
        }
    }
    stock(rates)
}

type Tree = ModelSearch<usize, usize, f64>;
type Eval<'a> = Measured<&'a FiniteModel>;
type Root = Prediction<usize, usize, f64>;
struct Context<'a> {
    md: &'a FiniteModel,
    s: usize,
    seed: u64,
    p: Vec<f64>,
    r: Vec<f64>,
    order: Vec<usize>,
    sd: f64,
}
struct Report {
    played: usize,
    mask: u32,
    signal: f64,
}
fn pick(values: &[f64]) -> usize {
    (0..values.len())
        .max_by(|&i, &j| values[i].total_cmp(&values[j]).then(j.cmp(&i)))
        .unwrap()
}

impl Context<'_> {
    fn initial(&self, model: &mut Eval<'_>) -> Root {
        let obs = Discrete::new(self.s, (0..N).collect::<Vec<_>>());
        let mut roots = vec![];
        model.initial(&[&obs], &mut roots);
        roots.pop().unwrap()
    }
    fn native(&self, model: &mut Eval<'_>, budget: u32, name: &str) -> Result<Report> {
        let root = self.initial(model);
        let mut tree = Tree::new(
            &root,
            Config {
                seed: self.seed,
                ..Config::default()
            },
        )?;
        let mut spec = match name {
            "adaptive" => Spec::adaptive(budget),
            _ => Spec::halving(budget),
        };
        if let Some(n) = name.strip_prefix('k') {
            spec.root = RootPolicy::Halving {
                candidates: n.parse()?,
            };
        }
        spec.noise = Noise::Zero;
        tree.begin(spec)?;
        model::single_until(&mut tree, model, 1, |o| o.visits().1 >= u64::from(budget))?;
        let out = tree.outcome();
        assert_eq!(out.visits().1, u64::from(budget));
        let mask = out
            .root_node()
            .touched_edges()
            .fold(0, |m, e| m | (1 << e.action));
        Ok(Report {
            played: out.played_action().unwrap(),
            mask,
            signal: 0.,
        })
    }
    fn schedule(
        &self,
        model: &mut Eval<'_>,
        budget: u32,
        width: usize,
        stage: bool,
    ) -> Result<Report> {
        let root = self.initial(model);
        let mut arms = Vec::new();
        let mut score = Vec::new();
        let mut mask = 0;
        let mut signal = None;
        for &a in &self.order[..width] {
            // This is a local mask over the one paid initial prediction. All lower decisions keep the original action set.
            let single = Prediction::Decision {
                handle: self.s,
                player: 0,
                value: root.value(),
                actions: vec![a],
                priors: vec![1.],
            };
            let mut tree = Tree::new(
                &single,
                Config {
                    seed: self.seed ^ (a as u64),
                    search_single_action: true,
                    ..Config::default()
                },
            )?;
            let mut spec = Spec::halving(budget);
            spec.noise = Noise::Zero;
            spec.root = RootPolicy::Interior;
            tree.begin(spec)?;
            let v = advance(&mut tree, model, 4)?;
            mask |= 1 << a;
            arms.push(tree);
            score.push(0.5 * (v + self.r[a]));
            if score.len() == 2 {
                signal = Some((self.p[self.order[2]] - score[0].max(score[1])) / self.sd);
            }
        }
        // Without elimination, every admitted arm receives its equal share including the four paid visits.
        let mut indices = (0..width).collect::<Vec<_>>();
        if stage {
            indices.sort_by(|&i, &j| score[j].total_cmp(&score[i]).then(i.cmp(&j)));
            indices.truncate(2);
        }
        let left = budget - 4 * width as u32;
        let size = indices.len() as u32;
        let mut chosen = indices[0];
        for (position, &rank) in indices.iter().enumerate() {
            let n = 4 + left / size + u32::from((position as u32) < left % size);
            let a = self.order[rank];
            if n > 4 {
                let v = advance(&mut arms[rank], model, n)?;
                score[rank] = 0.5 * (v + self.r[a]);
            }
            if score[rank] > score[chosen] || (score[rank] == score[chosen] && rank < chosen) {
                chosen = rank;
            }
        }
        Ok(Report {
            played: self.order[chosen],
            mask,
            signal: signal.unwrap(),
        })
    }
    fn decide(&self, budget: u32, name: &str) -> Result<Report> {
        let mut model = Measured::new(self.md);
        let report = if let Some(n) = name.strip_prefix('w') {
            self.schedule(&mut model, budget, n.parse()?, false)?
        } else if let Some(n) = name.strip_prefix('s') {
            self.schedule(&mut model, budget, n.parse()?, true)?
        } else {
            self.native(&mut model, budget, name)?
        };
        let counts = model.counts();
        assert_eq!(
            (counts.initial_rows, counts.recurrent_rows),
            (1, budget as usize)
        );
        assert_eq!(
            (counts.initial_batches, counts.recurrent_batches),
            (1, budget as usize)
        );
        assert_ne!(report.mask & (1 << report.played), 0);
        Ok(report)
    }
}
fn advance(tree: &mut Tree, model: &mut Eval<'_>, target: u32) -> Result<f64> {
    model::single_until(tree, model, 1, |o| o.visits().1 >= u64::from(target))?;
    let out = tree.outcome();
    assert_eq!(out.visits().1, u64::from(target));
    assert!(tree.drained());
    let edge = out.root_node().touched_edges().next().unwrap();
    assert_eq!(edge.visits, u64::from(target));
    Ok(edge.value().unwrap())
}

const METHODS: [&str; 12] = [
    "k2", "k3", "k4", "k8", "native", "adaptive", "w2", "w3", "w4", "w8", "s3", "s4",
];

fn replay(task: &str, seed: u64) -> Result<()> {
    let mut rng = Rng::new(seed);
    let mdp = match task {
        "stock" => stock([(); 3].map(|()| 0.1 + rng.open01()))?,
        "transit" => transit(&mut rng)?,
        _ => return Err("unknown task".into()),
    };
    let world = World { mdp };
    let mut states = (0..if task == "stock" { N } else { GROUP }).collect::<Vec<_>>();
    rng.shuffle(&mut states);
    let mut fits = Rng::new(rng.next_u64());
    let mut count = 0;
    let [a, b, c] = [(); 3].map(|()| world.sample(&mut fits, &mut count).unwrap());
    assert_eq!(count, if task == "stock" { 27648 } else { 13824 });
    let critic = solve(&b)?;
    let second = solve(&c)?;
    let md = FiniteModel::with_policy(
        &a,
        DISCOUNT,
        &critic,
        &priors(&a, &critic, Some((&c, &second)))?,
    )?;
    let aggregate = pooled([&a, &b, &c])?;
    let values = solve(&aggregate)?;
    let shared = if task == "stock" {
        Some(common_demand([&a, &b, &c])?)
    } else {
        None
    };
    let shared_values = shared.as_ref().map(solve).transpose()?;
    let optimal = solve(&world.mdp)?;
    for &s in &states[..GROUP] {
        let q = row(&a, s, &critic)?;
        let r = row(&c, s, &second)?;
        let p = q
            .iter()
            .zip(&r)
            .map(|(i, j)| 0.5 * (i + j))
            .collect::<Vec<_>>();
        let mut order = (0..N).collect::<Vec<_>>();
        order.sort_by(|&i, &j| p[j].total_cmp(&p[i]).then(i.cmp(&j)));
        let mean = p.iter().sum::<f64>() / N as f64;
        let sd = (p.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / N as f64).sqrt();
        assert!(sd > 0.);
        let gap = (p[order[2]] - p[order[0]]) / sd;
        let ctx = Context {
            md: &md,
            s,
            seed: rng.next_u64(),
            p,
            r,
            order,
            sd,
        };
        let direct = pick(&row(&aggregate, s, &values)?);
        let common = if let (Some(m), Some(v)) = (&shared, &shared_values) {
            pick(&row(m, s, v)?)
        } else {
            direct
        };
        for budget in [32, 64] {
            let mut prefix = None;
            print!("{seed} {budget} {gap} {} {direct} {common}", ctx.order[0]);
            for name in METHODS {
                let Report {
                    played,
                    mask,
                    signal,
                } = ctx.decide(budget, name)?;
                if name.starts_with(['w', 's']) {
                    assert_eq!(*prefix.get_or_insert(signal), signal);
                }
                print!(" {played} {mask}");
            }
            print!(" {}", prefix.unwrap());
            for v in row(&world.mdp, s, &optimal)? {
                print!(" {v}");
            }
            println!();
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    for line in io::stdin().lock().lines() {
        let line = line?;
        let (task, seed) = line.split_once(' ').unwrap();
        replay(task, seed.parse()?)?;
    }
    Ok(())
}
