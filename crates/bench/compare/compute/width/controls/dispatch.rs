// Extend the original task generator with a finite dispatch problem.
const DESTINATIONS: usize = 48;
const ROUNDS: usize = 3;

fn dispatch(rng: &mut Rng) -> Result<Mdp> {
    let terminal = POOL + ROUNDS * DESTINATIONS;
    let mut states = Vec::with_capacity(terminal + 1);
    for state in 0..terminal {
        let mut actions = vec![Vec::new(); DESTINATIONS];
        let root = state < POOL;
        let layer = if root {
            0
        } else {
            1 + (state - POOL) / DESTINATIONS
        };
        for (a, row) in actions
            .iter_mut()
            .enumerate()
            .take(if root { DESTINATIONS } else { 3 })
        {
            let target = if root {
                a
            } else {
                (state - POOL + [0, 1, 13][a]) % DESTINATIONS
            };
            let next = |k| {
                if layer == ROUNDS {
                    terminal
                } else {
                    POOL + layer * DESTINATIONS + (target + k) % DESTINATIONS
                }
            };
            let success = (4 + rng.next_u64() % 9) as f64 / 16.;
            let fare = (2 + rng.next_u64() % 9) as f64 / 16.;
            row.push(Branch::new(success, next(0), fare));
            row.push(Branch::new(1. - success, next(1), -2. / 16.));
        }
        states.push(actions);
    }
    states.push(vec![Vec::new(); DESTINATIONS]);
    Ok(Mdp::new(0, states)?)
}

pub fn draw(task: &str, seed: u64) -> Result<Pool> {
    let mut rng = Rng::new(seed);
    let (world, states) = if task == "dispatch" {
        (
            World {
                mdp: dispatch(&mut rng)?,
                rates: vec![],
            },
            (0..POOL).collect::<Vec<_>>(),
        )
    } else {
        let world = World::new(task, &mut rng)?;
        let mut states: Vec<_> = (0..world.mdp.states())
            .filter(|&s| world.mdp.legal(s).is_some_and(|a| a.len() > 1))
            .collect();
        rng.shuffle(&mut states);
        states.truncate(POOL);
        (world, states)
    };
    let mut fits = Rng::new(rng.next_u64());
    let mut observations = 0;
    let start = Instant::now();
    let dynamics = world.sample(&mut fits, &mut observations)?;
    let critic = solve(&world.sample(&mut fits, &mut observations)?)?;
    let independent = world.sample(&mut fits, &mut observations)?;
    let extra = solve(&independent)?;
    let model = Rc::new(FiniteModel::new(&dynamics, DISCOUNT, Some(&critic))?);
    let blended = Rc::new(FiniteModel::with_policy(
        &dynamics,
        DISCOUNT,
        &critic,
        &priors(&dynamics, &critic, Some((&independent, &extra)))?,
    )?);
    let mut inputs = Vec::new();
    for &state in &states {
        inputs.push(Input {
            state,
            seed: rng.next_u64(),
            q: row(&dynamics, state, &critic)?,
            r: row(&independent, state, &extra)?,
            model: Rc::clone(&model),
            blended: Rc::clone(&blended),
        });
    }
    let fit_ns = start.elapsed().as_nanos();
    let optimal = solve(&world.mdp)?;
    let labels = states
        .iter()
        .map(|&s| row(&world.mdp, s, &optimal))
        .collect::<Result<Vec<_>>>()?;
    Ok(Pool {
        inputs,
        labels,
        observations,
        fit_ns,
    })
}
