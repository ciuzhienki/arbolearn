use arbolearn::rl::{Decision, Discrete, evaluate};
use arbolearn_envs::{CartPole, Pendulum};

type Trial = (f64, usize);

// The reference callbacks in examples/cart_pole.rs and examples/continuous.rs.
fn cart(w: &[f64; 4], rng: &mut Rng) -> Trial {
    let mut policy = |obs: &Discrete<[f32; 4], usize>, _: &mut Rng| {
        let signal = obs
            .state
            .iter()
            .zip(w)
            .map(|(&x, w)| f64::from(x) * w)
            .sum::<f64>();
        Ok::<_, Infallible>(Decision::new(usize::from(signal > 0.)))
    };
    let r = evaluate(
        CartPole::default(),
        &mut policy,
        rng.next_u64(),
        1,
        CartPole::LIMIT,
    )
    .unwrap();
    (r.mean_reward(), r.mean_length() as usize)
}

fn pendulum(w: &[f64; 5], rng: &mut Rng) -> Trial {
    let mut policy = |&[c, s, v]: &[f32; 3], _: &mut Rng| {
        let features = [s, v, s * c, v * c, v * c * c];
        let signal = w
            .iter()
            .zip(features)
            .map(|(w, x)| w * f64::from(x))
            .sum::<f64>();
        Ok::<_, Infallible>(Decision::new([2. * (4. * signal).tanh() as f32]))
    };
    let r = evaluate(
        Pendulum::default(),
        &mut policy,
        rng.next_u64(),
        1,
        Pendulum::LIMIT,
    )
    .unwrap();
    (r.mean_reward(), r.mean_length() as usize)
}

fn binary(&risk: &bool, rng: &mut Rng) -> Trial {
    (
        if risk {
            10. * f64::from(rng.open01() < 0.5)
        } else {
            6.
        },
        1,
    )
}
