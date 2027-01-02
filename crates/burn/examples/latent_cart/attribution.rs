//! Separate changes to action values from changes to their weight in a two-action decision.

use super::*;
use arbolearn::model::{ModelSearch, single};
use arbolearn::rl::{
    Decision,
    latent::{Dynamics, State},
    planning::{LambdaModel, Model, PlanError},
};
use arbolearn::search::Spec;

type Root = Discrete<State, usize>;

#[derive(Clone, Copy)]
struct Scores {
    log_odds: f64,
    q_gap: f64,
    scale: f64,
    choice: usize,
}

impl Scores {
    fn pick(&self, scale: f64) -> usize {
        usize::from(self.log_odds + scale * self.q_gap > 0.)
    }
}

fn search(model: &mut LambdaModel<Dynamics>, obs: &Root, visits: u32) -> Result<Scores> {
    let mut roots = Vec::new();
    model.initial(&[obs], &mut roots);
    let root = roots.first().ok_or("missing decision")?;
    let mut tree = ModelSearch::new(root, Default::default()).map_err(PlanError::Search)?;
    let mut spec = Spec::halving(visits);
    spec.noise = Noise::Zero;
    tree.begin(spec).map_err(PlanError::Search)?;
    single(&mut tree, model, 1, || false).map_err(PlanError::Search)?;
    let outcome = tree.outcome();
    let node = outcome.root_node();
    let left = node.edge(0).ok_or("missing left action")?;
    let right = node.edge(1).ok_or("missing right action")?;
    if left.visits != right.visits || left.visits * 2 != u64::from(visits) {
        return Err("expected equal counts".into());
    }
    let result = Scores {
        log_odds: right.prior.ln() - left.prior.ln(),
        q_gap: right.value().ok_or("missing right Q")? - left.value().ok_or("missing left Q")?,
        scale: outcome.standardized_scale(left.visits),
        choice: outcome.played_action().ok_or("no action")?,
    };
    if result.pick(result.scale) != result.choice {
        return Err("reconstructed choice disagrees with the tree".into());
    }
    Ok(result)
}

pub(super) fn run(
    model: &Weights,
    features: Features,
    seed: u64,
    test: u64,
    trials: usize,
) -> Result<()> {
    for lambda in [0., 0.75, 1.] {
        let mut predictor = LambdaModel::new(model.model(GAMMA)?, lambda)?;
        let mut rng = Rng::new(0);
        let mut steps = Rng::new(811);
        let mut env = model.environment(features.live());
        let mut obs = env.reset(&mut rng)?;
        let mut flips = 0;
        let mut q_only = 0;
        let mut scale_only = 0;
        let mut both = 0;
        let mut joint = 0;
        let mut max_gap = 0_f64;
        for _ in 0..2048 {
            let a = search(&mut predictor, &obs, 8)?;
            let b = search(&mut predictor, &obs, 32)?;
            max_gap = max_gap.max((a.q_gap - b.q_gap).abs());
            if a.choice != b.choice {
                flips += 1;
                match (b.pick(a.scale) == b.choice, a.pick(b.scale) == b.choice) {
                    (true, false) => q_only += 1,
                    (false, true) => scale_only += 1,
                    (true, true) => both += 1,
                    (false, false) => joint += 1,
                }
            }
            let next = env.step(&usize::from(steps.open01() > 0.5), &mut rng)?;
            obs = if next.end.done() {
                env.reset(&mut rng)?
            } else {
                next.observation
            };
        }
        if lambda == 0. && max_gap > 1e-12 {
            return Err("an action return changed with zero trace weight".into());
        }
        println!(
            "Flip, {seed}, {lambda}, {flips}, {q_only}, {scale_only}, {both}, {joint}, {max_gap:e}"
        );
    }

    // A diagnostic policy runs two independent trees per decision. The second tree supplies just one component of the recommendation. The other component comes from the eight-visit tree.
    for use_deeper_q in [true, false] {
        let mut predictor = LambdaModel::new(model.model(GAMMA)?, 1.)?;
        let mut mix = |obs: &Root, _: &mut Rng| -> Result<Decision<usize>> {
            let a = search(&mut predictor, obs, 8)?;
            let b = search(&mut predictor, obs, 32)?;
            let choice = if use_deeper_q {
                b.pick(a.scale)
            } else {
                a.pick(b.scale)
            };
            Ok(Decision::new(choice))
        };
        let report = evaluate(
            model.environment(features.live()),
            &mut mix,
            test,
            trials,
            CartPole::LIMIT,
        )?;
        println!("Swap, {seed}, {use_deeper_q}, {:.6}", report.mean_length());
    }
    Ok(())
}
