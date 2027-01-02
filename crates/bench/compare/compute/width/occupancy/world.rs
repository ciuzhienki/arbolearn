//! Draw observations once and separate empirical planning from evaluation.

use super::{GAMMA, Result, STEPS};
use arbolearn::{
    rl::{
        mdp::{Branch, Mdp, Solution},
        planning::FiniteModel,
    },
    rng::Rng,
};
use arbolearn_envs::{CliffWalking, FrozenLake};

pub fn world(task: &str, rng: &mut Rng) -> Result<Mdp> {
    let demand = match task {
        "lake" => return Ok(FrozenLake::default().model()?),
        "lake8" => return Ok(FrozenLake::large().model()?),
        "cliff" => return Ok(CliffWalking::slippery().model()?),
        "stock" => [4, 11, 20],
        "shift" => [1, 7, 23],
        _ => return Err("unknown task".into()),
    };
    let weights = [(); 3].map(|_| 0.1 + rng.open01());
    let total = weights.iter().sum::<f64>();
    let mut states = Vec::new();
    for stock in 0..24 {
        let mut actions = Vec::new();
        for order in 0..24 {
            let supply = (stock + order).min(23);
            actions.push(
                demand
                    .into_iter()
                    .zip(weights)
                    .map(|(units, weight)| {
                        let sold = supply.min(units);
                        let left = supply - sold;
                        let reward = (sold as f64 - 0.45 * order as f64 - 0.12 * left as f64) / 23.;
                        Branch::new(weight / total, left, reward)
                    })
                    .collect(),
            );
        }
        states.push(actions);
    }
    Ok(Mdp::new(0, states)?)
}

struct Row {
    next: [(usize, f64); 3],
    counts: [[u8; 3]; 3],
}

pub struct Data {
    start: usize,
    width: usize,
    rows: Vec<Vec<Row>>,
    pub live: Vec<usize>,
}

impl Data {
    pub fn draw(mdp: &Mdp, rng: &mut Rng) -> Result<Self> {
        let mut live = Vec::new();
        let mut rows = Vec::new();
        for s in 0..mdp.states() {
            let mut actions = Vec::new();
            for &a in mdp.legal(s).ok_or("unknown state")? {
                let e = mdp.outcomes(s, a).ok_or("missing action")?;
                if a != actions.len() || e.len() != 3 {
                    return Err("unexpected topology".into());
                }
                let mut counts = [[0; 3]; 3];
                for batch in &mut counts {
                    for _ in 0..16 {
                        let x = rng.open01();
                        let k = usize::from(x >= e[0].probability)
                            + usize::from(x >= e[0].probability + e[1].probability);
                        batch[k] += 1;
                    }
                }
                actions.push(Row {
                    next: std::array::from_fn(|i| (e[i].next, e[i].reward)),
                    counts,
                });
            }
            if !actions.is_empty() {
                live.push(s);
            }
            rows.push(actions);
        }
        Ok(Self {
            start: mdp.start(),
            width: mdp.actions(),
            rows,
            live,
        })
    }

    // Two counts suffice for the three possible outcomes of sixteen draws.
    pub fn codes(&self) -> impl Iterator<Item = usize> + '_ {
        self.rows
            .iter()
            .flatten()
            .flat_map(|r| r.counts.map(|c| 17 * usize::from(c[0]) + usize::from(c[1])))
    }

    fn fit(&self, batch: Option<usize>) -> Result<Mdp> {
        let mut states = Vec::new();
        for state in &self.rows {
            let mut actions = Vec::new();
            for row in state {
                let mut law = Vec::new();
                for j in 0..3 {
                    let p = match batch {
                        Some(k) => f64::from(row.counts[k][j]) / 16.,
                        None => row.counts.iter().map(|c| f64::from(c[j])).sum::<f64>() / 48.,
                    };
                    if p > 0. {
                        let (next, reward) = row.next[j];
                        law.push(Branch::new(p, next, reward));
                    }
                }
                actions.push(law);
            }
            actions.resize_with(self.width, Vec::new);
            states.push(actions);
        }
        Ok(Mdp::new(self.start, states)?)
    }

    pub fn pooled(&self) -> Result<Solution> {
        solve(&self.fit(None)?)
    }
}

pub fn solve(graph: &Mdp) -> Result<Solution> {
    let solution = graph.value_iteration(GAMMA, 1e-12, 1024)?;
    if solution.residual > 1e-12 {
        return Err("Bellman residual".into());
    }
    Ok(solution)
}

fn best(row: &[f64]) -> usize {
    (1..row.len()).fold(0, |i, j| if row[j] > row[i] { j } else { i })
}

pub struct Fit {
    pub a: Mdp,
    pub b: Solution,
    pub c: Solution,
    pub zero: Vec<usize>,
    q: Vec<Vec<f64>>,
    r: Vec<Vec<f64>>,
    mean: Vec<Vec<f64>>,
}

impl Fit {
    pub fn new(data: &Data) -> Result<Self> {
        let a = data.fit(Some(0))?;
        let b = solve(&data.fit(Some(1))?)?;
        let other = data.fit(Some(2))?;
        let c = solve(&other)?;
        let mut q = Vec::new();
        let mut r = Vec::new();
        let mut mean = Vec::new();
        let mut zero = Vec::new();
        for &s in &data.live {
            let forecast = |model: &Mdp, values: &[f64]| -> Result<Vec<f64>> {
                (0..model.actions())
                    .map(|i| Ok(model.action_value(s, i, GAMMA, values)?))
                    .collect()
            };
            let first = forecast(&a, &b.values)?;
            let second = forecast(&other, &c.values)?;
            let average: Vec<_> = first
                .iter()
                .zip(&second)
                .map(|(x, y)| 0.5 * (x + y))
                .collect();
            zero.push(best(&average));
            mean.push(average);
            q.push(first);
            r.push(second);
        }
        Ok(Self {
            a,
            b,
            c,
            q,
            r,
            mean,
            zero,
        })
    }

    pub fn model(&self, live: &[usize]) -> Result<FiniteModel> {
        let mut priors = vec![vec![0.; self.a.actions()]; self.a.states()];
        for (&s, row) in live.iter().zip(&self.mean) {
            let average = row.iter().sum::<f64>() / row.len() as f64;
            let std =
                (row.iter().map(|q| (q - average).powi(2)).sum::<f64>() / row.len() as f64).sqrt();
            for (weight, x) in priors[s].iter_mut().zip(row) {
                *weight = if std == 0. {
                    1.
                } else {
                    ((x - average) / std).exp()
                };
            }
        }
        Ok(FiniteModel::with_policy(
            &self.a,
            GAMMA,
            &self.b.values,
            &priors,
        )?)
    }

    pub fn direct(&self, i: usize) -> usize {
        best(&self.q[i])
    }

    pub fn gap(&self) -> Vec<u64> {
        self.q
            .iter()
            .zip(&self.r)
            .enumerate()
            .map(|(i, (q, r))| {
                let cost = 0.5 * (q[best(q)] + r[best(r)]) - self.mean[i][self.zero[i]];
                (cost.max(0.) * 1e9).round() as u64
            })
            .collect()
    }

    pub fn visits(&self, live: &[usize]) -> Result<Vec<u64>> {
        let mut total = vec![0.; self.a.states()];
        let mut mass = total.clone();
        mass[self.a.start()] = 1.;
        let mut next = total.clone();
        for _ in 0..STEPS {
            next.fill(0.);
            for (&s, &action) in live.iter().zip(&self.zero) {
                if mass[s] == 0. {
                    continue;
                }
                total[s] += mass[s];
                for e in self.a.outcomes(s, action).ok_or("missing forecast")? {
                    next[e.next] += GAMMA * mass[s] * e.probability;
                }
            }
            std::mem::swap(&mut next, &mut mass);
        }
        Ok(live
            .iter()
            .map(|&s| (total[s] * 1e9).round() as u64)
            .collect())
    }
}
