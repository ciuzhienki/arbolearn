// Only the simulator sees true probabilities. The fit gets occupied slots and observed pairs.
use super::{BLOCKS, METHODS, P, SHORT, average, direct, parts, search, searches, top, values};
use arbolearn::rl::{Discrete, mdp::Solution, planning::Model};
use std::io::Write;

type Observations = Vec<Vec<Vec<(usize, f64)>>>;

fn observe(mdp: &Mdp, rng: &mut Rng) -> Result<(Observations, usize)> {
    let mut samples = vec![vec![vec![]; mdp.actions()]; mdp.states()];
    let mut n = 0;
    for (s, state) in samples.iter_mut().enumerate() {
        for (a, row) in state.iter_mut().enumerate() {
            if let Some(edges) = mdp.outcomes(s, a) {
                for _ in 0..48 {
                    let i = rng
                        .weighted_index(edges.iter().map(|e| e.probability))
                        .ok_or("invalid row")?;
                    row.push((edges[i].next, edges[i].reward));
                }
                n += 48;
            }
        }
    }
    Ok((samples, n))
}

fn fit(data: &Observations, id: usize) -> Result<Mdp> {
    let (i, j) = BLOCKS[id];
    let mut states = Vec::with_capacity(data.len());
    for state in data {
        let mut choices = Vec::with_capacity(state.len());
        for samples in state {
            let mut row: Vec<Branch> = vec![];
            if !samples.is_empty() {
                for &(next, reward) in &samples[i..j] {
                    if let Some(old) = row
                        .iter_mut()
                        .find(|b| b.next == next && b.reward == reward)
                    {
                        old.probability += 1.;
                    } else {
                        row.push(Branch::new(1., next, reward));
                    }
                }
                for b in &mut row {
                    b.probability /= (j - i) as f64;
                }
            }
            choices.push(row);
        }
        states.push(choices);
    }
    Ok(Mdp::new(0, states)?)
}

fn forecasts(models: &[Mdp], solutions: &[Solution], name: &str, s: usize) -> Result<Vec<f64>> {
    average(name, |i, j| row(&models[i], s, &solutions[j].values))
}

pub fn run(out: &mut impl Write, task: &str, seed: u64) -> Result<()> {
    let mut rng = Rng::new(seed);
    let (world, states) = if task == "dispatch" {
        (dispatch(&mut rng)?, (0..POOL).collect::<Vec<_>>())
    } else {
        let world = World::new(task, &mut rng)?.mdp;
        let mut states = (0..world.states())
            .filter(|&s| world.legal(s).is_some_and(|a| a.len() > 1))
            .collect::<Vec<_>>();
        rng.shuffle(&mut states);
        states.truncate(POOL);
        (world, states)
    };
    let mut stream = Rng::new(rng.next_u64());
    let seeds = [(); POOL].map(|_| rng.next_u64());
    let mut order = Rng::new(!seed);
    let start = Instant::now();
    let (data, n) = observe(&world, &mut stream)?;
    writeln!(out, "\t{n}\t{}", start.elapsed().as_nanos())?;
    let mut blocks = [0, 1, 2, 3, 4, 5];
    order.shuffle(&mut blocks);
    let mut fits = vec![];
    for id in blocks {
        let start = Instant::now();
        let model = fit(&data, id)?;
        let fit_ns = start.elapsed().as_nanos();
        let start = Instant::now();
        let sol = model.value_iteration(DISCOUNT, 1e-12, 1024)?;
        let solve_ns = start.elapsed().as_nanos();
        if sol.residual > 1e-12 {
            return Err("unconverged block".into());
        }
        let mut edges = 0;
        for s in 0..model.states() {
            for &a in model.legal(s).unwrap() {
                edges += model.outcomes(s, a).unwrap().len();
            }
        }
        writeln!(
            out,
            "B\t{id}\t{fit_ns}\t{edges}\t{solve_ns}\t{}\t{}\t0\t0\t0",
            sol.sweeps + 1,
            sol.residual
        )?;
        fits.push((id, model, sol));
    }
    fits.sort_by_key(|x| x.0);
    let (models, mut sol): (Vec<_>, Vec<_>) = fits.into_iter().map(|(_, m, s)| (m, s)).unzip();
    let start = Instant::now();
    let short = models[P].value_iteration(DISCOUNT, 0., 1)?;
    writeln!(
        out,
        "H\t{}\t{}",
        start.elapsed().as_nanos(),
        short.sweeps + 1
    )?;
    sol.push(short);
    let mut methods = METHODS;
    order.shuffle(&mut methods);
    for name in methods {
        let forecast = |s| forecasts(&models, &sol, name, s);
        let cached;
        let (cache_ns, actions) = match name {
            "Pool" => (0, &sol[P].actions),
            "Short" => (0, &sol[SHORT].actions),
            "r" => (0, &sol[2].actions),
            "Repeat" => (0, &sol[3].actions),
            _ => {
                let start = Instant::now();
                cached = (0..models[P].states())
                    .map(|s| {
                        let q = forecast(s)?;
                        Ok((!q.is_empty()).then(|| top(&q)))
                    })
                    .collect::<Result<Vec<_>>>()?;
                (start.elapsed().as_nanos(), &cached)
            }
        };
        direct(out, name, cache_ns, Some(actions), &states, forecast)?;
        if !matches!(name, "Pool" | "Short" | "Mean") {
            continue;
        }
        let (i, j) = parts(name)[0];
        let dynamics = &models[i];
        let start = Instant::now();
        let policy = (0..dynamics.states())
            .map(|s| {
                let mut w = standardize(&forecast(s)?);
                w.iter_mut().for_each(|x| *x = x.exp());
                w.resize(dynamics.actions(), 0.);
                Ok(w)
            })
            .collect::<Result<Vec<_>>>()?;
        let graph = FiniteModel::with_policy(dynamics, DISCOUNT, &sol[j].values, &policy)?;
        let ns = start.elapsed().as_nanos();
        writeln!(
            out,
            "G\t{name}\t{ns}\t{}\t{}",
            graph.nodes().len(),
            graph.nodes().iter().map(|n| n.edges.len()).sum::<usize>()
        )?;
        searches(out, seed, name, |k, b| {
            let start = Instant::now();
            let obs = Discrete::new(states[k], (0..dynamics.actions()).collect::<Vec<_>>());
            let mut root = vec![];
            (&graph).initial(&[&obs], &mut root);
            search(
                &graph,
                root.pop().ok_or("missing root")?,
                b,
                seeds[k],
                start,
            )
        })?;
    }
    let optimal = solve(&world)?;
    for (&s, &key) in states.iter().zip(&seeds) {
        write!(out, "R\t{s}\t{key}")?;
        values(out, &row(&world, s, &optimal)?)?;
        writeln!(out)?;
    }
    Ok(())
}

#[test]
fn final_action_uses_returned_continuation() -> Result<()> {
    let mdp = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 2, 1.)], vec![Branch::new(1., 1, 0.)]],
            vec![vec![Branch::new(1., 2, 2.)], vec![]],
            vec![vec![], vec![]],
        ],
    )?;
    let step = mdp.value_iteration(DISCOUNT, 0., 1)?;
    assert_eq!(step.sweeps, 1);
    assert_eq!(step.values, vec![1., 2., 0.]);
    assert_eq!(step.actions[0], Some(1));
    assert_eq!(row(&mdp, 0, &step.values)?, vec![1., 1.8]);
    Ok(())
}

#[test]
fn only_observed_pairs() -> Result<()> {
    let mut data = vec![vec![vec![(0, 1.); 48]]];
    data[0][0][16] = (0, -2.);
    let a = fit(&data, 0)?;
    let p = fit(&data, P)?;
    assert_eq!(a.outcomes(0, 0).unwrap(), [Branch::new(1., 0, 1.)]);
    assert_eq!(p.outcomes(0, 0).unwrap()[1].probability, 1. / 48.);
    Ok(())
}
