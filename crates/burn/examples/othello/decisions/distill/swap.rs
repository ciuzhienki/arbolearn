//! Vary each source of search predictions independently. The student with the smaller training budget supplies the reference policy and critic.

use super::*;
use arbolearn::driver::ActorCritic;

pub(super) fn cross<P, C>(
    actor: &Prediction<P, Planes>,
    critic: &Prediction<C, Planes>,
    test: &[Case],
    budgets: &[u32],
) -> Result<Evaluation> {
    with_evaluator(actor, test, budgets, None, || {
        ActorCritic::new(Model::new(actor), Model::new(critic))
    })
}

fn describe<M>(
    network: &Prediction<M, Planes>,
    test: &[Case],
    children: &[(Othello, ZeroSum)],
    budget: u32,
    seed: u64,
) -> Result<()> {
    let mut mass = 0.;
    let mut concentration = 0.;
    let mut distance = 0.;
    let rows = network.predict(&test.iter().map(|case| &case.root.state).collect::<Vec<_>>())?;
    if rows.len() != test.len() {
        return Err("missing student policy".into());
    }
    for (prediction, case) in rows.iter().zip(test) {
        if prediction.actions != case.root.actions
            || prediction.priors.len() != prediction.actions.len()
        {
            return Err("misaligned student policy".into());
        }
        for (&p, &action) in prediction.priors.iter().zip(&prediction.actions) {
            let p = f64::from(p);
            if regret(case, action)? == 0 {
                mass += p;
            }
            concentration += p * p;
        }
    }
    for batch in children.chunks(128) {
        let rows = network.predict(&batch.iter().map(|(s, _)| s).collect::<Vec<_>>())?;
        if rows.len() != batch.len() {
            return Err("missing student value".into());
        }
        for (row, (_, exact)) in rows.iter().zip(batch) {
            distance += (row.value.0 - exact.0).powi(2);
        }
    }
    println!(
        "student={budget} seed={seed} optimal_mass={:.6} concentration={:.6} child_mse={:.6}",
        mass / test.len() as f64,
        concentration / test.len() as f64,
        distance / children.len() as f64
    );
    Ok(())
}

pub(in super::super::super) fn swap(dataset_seed: u64, initialization: u64) -> Result<()> {
    let cases = dataset(640, dataset_seed)?;
    let (training, test) = cases.split_at(512);
    let (_, children) = diagnosis::check_split(training, test)?;
    let teacher = fit(
        training.iter().map(|c| (c, &c.target.info)).collect(),
        initialization,
    )?;
    let network = frozen(&teacher)?;
    let (_, early) = teach(&network, training, Mode::Pgx, 8, None)?;
    let (_, later) = teach(&network, training, Mode::Pgx, 32, None)?;
    println!("swap dataset={dataset_seed} teacher={initialization}");
    for (budget, labels) in [(8, &early), (32, &later)] {
        let (mass, regret) = check_policy(training, labels)?;
        println!("labels={budget} optimal_mass={mass:.6} regret={regret:.6}");
    }
    let budgets = [8, 32, 128];
    for seed in STARTS {
        let a = fit(training.iter().zip(&early).collect(), seed)?;
        let b = fit(training.iter().zip(&later).collect(), seed)?;
        let x = frozen(&a)?;
        let y = frozen(&b)?;
        describe(&x, test, &children, 8, seed)?;
        describe(&y, test, &children, 32, seed)?;
        let base = evaluate(&x, test, &budgets, None)?;
        base.report("actor8-critic8", seed, &base)?;
        cross(&y, &x, test, &budgets)?.report("actor32-critic8", seed, &base)?;
        cross(&x, &y, test, &budgets)?.report("actor8-critic32", seed, &base)?;
        evaluate(&y, test, &budgets, None)?.report("actor32-critic32", seed, &base)?;
    }
    Ok(())
}
