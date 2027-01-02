//! One independent Pendulum prefix per example. Only a paid query runs the teacher.
use super::Result;
use arbolearn::{learning::linear::Linear, rl::Env, rng::Rng, root::masked_argmax};
use arbolearn_envs::Pendulum;

pub type State = [f32; 3];
pub type Row = ([f64; 4], usize);
pub type Model = Linear<4, 3>;

const PREFIX: usize = 4;
const TORQUE: [f32; 3] = [0., -2., 2.];
const HORIZON: usize = 8;
pub const INPUT_COST: usize = 1 + PREFIX;
pub const LABEL_COST: usize = TORQUE.len() * HORIZON;

pub fn features([cos, sin, speed]: State) -> [f64; 4] {
    [1., f64::from(cos), f64::from(sin), f64::from(speed) / 8.]
}

pub fn input(rng: &mut Rng) -> Result<State> {
    let mut env = Pendulum::default();
    let mut state = env.reset(rng)?;
    for _ in 0..PREFIX {
        let torque = (4. * rng.open01() - 2.) as f32;
        state = env.step(&[torque], rng)?.observation;
    }
    Ok(state)
}

// Each rollout starts at the same public observation. Ties keep the earlier torque.
pub fn label(state: State) -> Result<Row> {
    let mut returns = [0.; TORQUE.len()];
    for (reward, torque) in returns.iter_mut().zip(TORQUE) {
        let mut current = state;
        for _ in 0..HORIZON {
            let step = Pendulum::predict(current, [torque])?;
            *reward += step.reward;
            current = step.observation;
        }
    }
    Ok((features(state), masked_argmax(&returns, None, None)?.0))
}

pub fn labelled(mut rng: Rng, count: usize) -> Result<Vec<Row>> {
    (0..count).map(|_| label(input(&mut rng)?)).collect()
}

// Half the Brier loss over all classes stays in [0, 1]. Report accuracy separately.
pub fn evaluate(model: &Model, rows: &[Row]) -> Result<(f64, f64)> {
    let mut brier = 0.;
    let mut correct = 0;
    for &(x, y) in rows {
        let p = model.probabilities(x)?;
        correct += usize::from(masked_argmax(&p, None, None)?.0 == y);
        for (k, mass) in p.into_iter().enumerate() {
            brier += (mass - f64::from(k == y)).powi(2);
        }
    }
    let n = rows.len() as f64;
    Ok((0.5 * brier / n, correct as f64 / n))
}
