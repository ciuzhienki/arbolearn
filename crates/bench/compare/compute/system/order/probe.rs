//! Two exact constructions on fixed pairs, followed by a separate replay check.

mod pause;

use arbolearn::rl::{Discrete, control::EpsilonGreedy};
#[cfg(feature = "cpu-fast")]
use arbolearn_burn::Error;
use arbolearn_burn::{Device, Dqn, DqnConfig, Mlp, MlpWeights};

#[allow(dead_code)]
#[path = "../../history/average.rs"]
mod history;
#[cfg(feature = "cpu-fast")]
#[path = "../../../../../burn/src/planning/_average.rs"]
mod tail;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const U: f64 = 1. / 16_777_216.;
const SHIFTS: [f64; 9] = [-2., -1., 2., 2., 2., 2., 2., 0., 2.];

fn model(i: usize, projection: bool) -> MlpWeights {
    // The biases start at 32 and 96. Slots 50, 53, and 62 project units 0, 1, and 4 onto action 2.
    let mut w = vec![0.; 99];
    let z = [0.125, 0.125, -0.25][i % 3];
    w[32..48].fill(1.);
    if projection {
        w[32] += z;
        w[50] = 1. + z;
        w[53] = U / 2.;
        w[62] = -1.;
        w[96] = U / 4.;
        w[98] = -2. * z;
    } else {
        w[33] += z;
        w[50] = 1. + U * SHIFTS[i];
        w[53] = z;
        w[96] = U;
        w[98] = -1. - z;
    }
    MlpWeights {
        inputs: 2,
        hidden: 16,
        outputs: 3,
        data: w,
    }
}

fn scores(w: &MlpWeights) -> Result<Vec<(&'static str, [f64; 2])>> {
    let d = Device::flex();
    let views = [[1., 0.], [0., 1.]].map(|x| Discrete::new(x, [2, 0]));
    let mut results = Vec::new();
    for (name, explicit) in [("DQN", false), ("explicit", true)] {
        let m = Mlp::from_weights(w, &d)?;
        let imported = m.export()?;
        assert_eq!(imported.data[50], f64::from(w.data[50] as f32));
        let learner = Dqn::new(
            if explicit { m.with_reductions() } else { m },
            &d,
            DqnConfig::default(),
        )?;
        let q = learner
            .policy(EpsilonGreedy::GREEDY)
            .values(&views.each_ref())?;
        assert_eq!(q[0], q[1]);
        results.push((name, [q[0][0], q[0][1]]));
    }
    #[cfg(feature = "cpu-fast")]
    {
        use arbolearn::rl::{Step, Transition};
        use arbolearn_burn::dqn::plan::{DecisionLoss, MlpSchedule};
        // The CPU plan needs a nonempty schedule. Only predict on the initial weights.
        let rows = views.map(|observation| Transition {
            next: Step::new(observation.clone(), 0.),
            observation,
            action: 2,
            info: (),
        });
        let mut schedule = MlpSchedule::new(2, 3, DqnConfig::default())?;
        schedule.push(&rows.each_ref())?;
        let plan = schedule.decisions()?;
        let q = plan
            .start(w, DecisionLoss::Huber)?
            .predict(&[1., 0., 0., 1.])?;
        assert_eq!(q[..3], q[3..]);
        results.push(("CPU plan", [f64::from(q[2]), f64::from(q[0])]));
    }
    Ok(results)
}

fn check(projection: bool) -> Result<()> {
    let mut recursive = history::Average::new(history::Rule::Uniform, 9);
    let mut mean = model(0, projection);
    mean.data.fill(0.);
    #[cfg(feature = "cpu-fast")]
    let mut tail = tail::TailAverage::new(9, 8)?.start(96)?;
    for i in 0..9 {
        let w = model(i, projection);
        for (_, [a, b]) in scores(&w)? {
            assert!(a - b > 0.01562);
        }
        recursive.push(&w.data, &[])?;
        for (s, x) in mean.data.iter_mut().zip(&w.data) {
            *s += x;
        }
        #[cfg(feature = "cpu-fast")]
        tail.sample(32 + i * 8, || Ok(narrow(&w)))?;
    }
    for v in &mut mean.data {
        *v /= 9.;
    }
    let summed = scores(&mean)?;
    #[cfg(feature = "cpu-fast")]
    {
        let result = tail.finish(narrow(&model(8, projection)))?;
        assert_eq!(result, narrow(&mean));
        let mut readout = mean.clone();
        readout.data = result.into_iter().map(f64::from).collect();
        assert_eq!(scores(&readout)?, summed);
    }
    for (name, [a, b]) in summed {
        if projection {
            assert!(a == 0. || a == U / 2.);
            assert_eq!(b, U / 4.);
            println!(
                "{name} projection selects slot {}",
                if a > b { 2 } else { 0 }
            );
        } else {
            assert_eq!([a, b], [0., U]);
        }
    }
    if !projection {
        let weights = recursive.weights().ok_or("no mean")?;
        assert_eq!(mean.data[50], 1. + U);
        assert_eq!(weights[50].to_bits(), mean.data[50].to_bits() + 1);
        mean.data.copy_from_slice(weights);
        for (name, pair) in scores(&mean)? {
            assert_eq!(pair, [2. * U, U]);
            println!("{name} selects slot 0 after summing and slot 2 after recursive averaging");
        }
    }
    Ok(())
}

#[cfg(feature = "cpu-fast")]
fn narrow(w: &MlpWeights) -> Vec<f32> {
    w.data.iter().map(|&x| x as f32).collect()
}

fn main() -> Result<()> {
    check(false)?;
    check(true)?;
    pause::check()
}
