//! Compare fixed and widening proposals before the first repeated root visit.
//! Check complete outcomes against one ordinary Tree per root before timing.
use arbolearn::rl::{
    Step,
    planning::{
        SampledPlanner,
        proposals::{Prediction, Proposal},
    },
};
use arbolearn::rng::Rng;
use arbolearn::sampled::{Outcome, Tree, TreeConfig, Widening};
use std::{
    convert::Infallible,
    hint::black_box,
    num::{NonZeroU32, NonZeroUsize},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const GAMMA: f64 = 0.97;

#[derive(Default)]
struct Model {
    calls: usize,
    rows: usize,
    max: usize,
}

fn draw(x: f64, rng: &mut Rng) -> f64 {
    (rng.open01() - 0.5 - x).clamp(-1., 1.)
}

fn estimate(x: f64) -> f64 {
    -x * x
}

fn simulate(x: f64, a: f64, rng: &mut Rng, mixed: bool) -> Step<f64> {
    let y = 0.8 * x + a + (rng.open01() - 0.5) * 0.25;
    let reward = -(x * x + 0.1 * a * a);
    if mixed && y.abs() < 0.15 {
        Step::terminal(y, reward)
    } else {
        Step::new(y, reward)
    }
}

impl Proposal<f64> for Model {
    type Parameters = ();
    type Action = f64;
    type Candidate = f64;
    type Error = Infallible;

    fn predict(
        &mut self,
        states: &[&f64],
        out: &mut Vec<Prediction<()>>,
    ) -> std::result::Result<(), Infallible> {
        self.calls += 1;
        self.rows += states.len();
        self.max = self.max.max(states.len());
        out.extend(states.iter().map(|&&x| Prediction {
            policy: (),
            value: estimate(x),
        }));
        Ok(())
    }

    fn draw(
        &self,
        x: &f64,
        _: &(),
        _: usize,
        rng: &mut Rng,
    ) -> std::result::Result<f64, Infallible> {
        Ok(draw(*x, rng))
    }

    fn action(&self, candidate: f64) -> f64 {
        candidate
    }
}

fn reference(seed: u64, x: f64, config: TreeConfig, mixed: bool) -> Result<Outcome<f64>> {
    let mut tree = Tree::new(x, config, seed)?;
    while let Some(req) = tree.request(|state, rng| draw(*state, rng))? {
        let step = simulate(*req.state, req.action, &mut Rng::new(req.seed), mixed);
        tree.resolve(
            step.backup(GAMMA),
            estimate(step.observation),
            Some(step.observation),
        )?;
    }
    tree.outcome().ok_or_else(|| "empty root".into())
}

fn trial(
    n: usize,
    visits: u32,
    depth: u32,
    limit: usize,
    mixed: bool,
    widening: bool,
    repeats: usize,
) -> Result<()> {
    let states = (0..n)
        .map(|i| 2. * (i as f64 + 0.5) / n as f64 - 1.)
        .collect::<Vec<_>>();
    let roots = states
        .iter()
        .enumerate()
        .map(|(i, x)| (71_000 + i as u64, x))
        .collect::<Vec<_>>();
    let step = |x: &f64, a: &f64, rng: &mut Rng| Ok::<_, Infallible>(simulate(*x, *a, rng, mixed));
    let mut planner = SampledPlanner::new(step, Model::default(), visits);
    planner.config.max_depth = depth;
    planner.batch_limit = NonZeroUsize::new(limit);
    planner.gamma = GAMMA;
    if !widening {
        planner.config.actions =
            Widening::Fixed(NonZeroU32::new(visits + 3).ok_or("invalid width")?);
    }
    let results = planner.search(&roots)?;
    if results.len() != n {
        return Err("missing root".into());
    }
    for (&(seed, &x), row) in roots.iter().zip(&results) {
        if *row != reference(seed, x, planner.config, mixed)? {
            return Err("root policy, value or work changed".into());
        }
    }
    drop(results);
    let Model { calls, rows, max } = planner.model;
    let count = repeats.div_ceil(n * visits as usize).max(1);
    let start = Instant::now();
    for _ in 0..count {
        black_box(planner.search(black_box(&roots))?);
    }
    let ns = start.elapsed().as_nanos() as f64 / count as f64;
    println!(
        "{n},{visits},{depth},{limit},{mixed},{widening},{calls},{rows},{max},{count},{ns:.3}"
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let repeats = args
        .next()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(32_768);
    if repeats == 0 || args.next().is_some() {
        return Err("usage: frontier [minimum_simulations_per_case]".into());
    }
    println!("roots,visits,depth,limit,mixed,widening,calls,rows,largest,repeats,ns");
    for depth in [1, 12] {
        for (n, v, l) in [
            (1, 7, 0),
            (3, 7, 0),
            (7, 3, 0),
            (17, 31, 0),
            (63, 95, 32),
            (1, 31, 1),
            (32, 11, 128),
        ] {
            for mixed in [false, true] {
                trial(n, v, depth, l, mixed, false, repeats)?;
            }
        }
        for n in [1, 7, 31] {
            for v in [1, 2, 3] {
                trial(n, v, depth, 0, true, true, repeats)?;
            }
        }
    }
    Ok(())
}
