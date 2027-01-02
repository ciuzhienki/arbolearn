//! Private entry point in the example's CPU implementation. Do not export from the library.

use super::{Error, MlpSchedule, Replay, Shape, State, Work};
use arbolearn::rl::{Discrete, Env, Step};
use arbolearn::rng::Rng;
use std::fmt::Write as _;
use std::time::Instant;

include!("cart.inc");

mod learner;
mod replay;

const SHAPE: Shape = Shape {
    input: 2,
    width: 32,
    output: 3,
};

fn bits(w: &[f32]) -> String {
    let mut s = String::with_capacity(8 * w.len());
    for x in w {
        write!(s, "{:08x}", x.to_bits()).expect("writing to a string");
    }
    s
}

fn initialize(seed: u64) -> Result<Vec<f32>> {
    let model = crate::Mlp::new(2, 32, 3, &crate::default_device(), seed)?;
    Ok(SHAPE.pack(&model.export()?))
}

fn starts(seed: u64) -> Result<Vec<Cart>> {
    let mut rng = Rng::new(seed);
    let mut all = Vec::with_capacity(160);
    for _ in 0..128 {
        let mut cart = Cart::default();
        cart.reset(&mut rng)?;
        all.push(cart);
    }
    for sign in [1., -1.] {
        for i in 0..4 {
            for j in 0..4 {
                let cart = Cart {
                    position: sign * (0.095 + 0.003 * f64::from(i) / 3.),
                    velocity: -sign * (0.1695 + 0.001 * f64::from(j) / 3.),
                };
                if !replay::protected(cart.view().state) {
                    return Err("missing protected start".into());
                }
                all.push(cart);
            }
        }
    }
    Ok(all)
}

fn policy(w: &[f32], cart: &Cart) -> Result<usize> {
    let [p, v] = cart.view().state;
    let mut hidden = [0.; 32];
    // Set the one-row inference order explicitly, independent of the training GEMM.
    for (j, h) in hidden.iter_mut().enumerate() {
        let a = p * w[j] + v * w[j + 32] + w[j + 64];
        if !a.is_finite() {
            return Err(Error::NonFiniteLoss.into());
        }
        *h = a.max(0.);
    }
    let mut best = (0, f32::NEG_INFINITY);
    for action in 0..3 {
        let q = SHAPE.value(w, &hidden, action);
        if !q.is_finite() {
            return Err(Error::NonFiniteLoss.into());
        }
        if q > best.1 {
            best = (action, q);
        }
    }
    Ok(best.0)
}

fn score(starts: &[Cart], tag: &str, read: char, w: &[f32]) -> Result<String> {
    if w.len() != 195 || !w.iter().all(|v| v.is_finite()) {
        return Err(Error::NonFiniteLoss.into());
    }
    let mut traces = String::with_capacity(starts.len() * (LIMIT + 1));
    let mut rng = Rng::new(0);
    let now = Instant::now();
    for (episode, mut cart) in starts.iter().copied().enumerate() {
        if episode != 0 {
            traces.push(',');
        }
        for _ in 0..LIMIT {
            let action = policy(w, &cart)?;
            traces.push(['0', '1', '2'][action]);
            if cart.step(&action, &mut rng)?.end.done() {
                break;
            }
        }
    }
    let elapsed = now.elapsed().as_nanos();
    Ok(format!(
        "read\t{tag}\t{read}\t{elapsed}\t{}\t{traces}",
        bits(w)
    ))
}

impl MlpSchedule {
    #[doc(hidden)]
    pub fn braking_screen() -> Result<()> {
        let args: Vec<_> = std::env::args().skip(1).collect();
        if args == ["self-test"] {
            return learner::check();
        }
        if args.len() < 8 || args[0] != "trial" {
            return Err("expected self-test or trial with inputs".into());
        }
        let data = replay::prepare(
            &args[1..7]
                .iter()
                .map(|s| s.parse::<u64>())
                .collect::<std::result::Result<Vec<_>, _>>()?,
        )?;
        for key in &args[7..] {
            let now = Instant::now();
            if let Err(error) = learner::trial(&data, key) {
                if !matches!(error.downcast_ref::<Error>(), Some(Error::NonFiniteLoss)) {
                    return Err(error);
                }
                println!("fail\t{key}\t{}", now.elapsed().as_nanos());
            }
        }
        Ok(())
    }
}
