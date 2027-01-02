//! Learn a predictive state without velocity labels. The environment wrapper removes the two private coordinates before collecting any trajectory.

use super::*;
use arbolearn::rl::{EnvExt, Replay, planning::OneStep};
use cart_model::{Encoder, Memory, Sample, stream, task};
use cart_model::{displacement, record};

const INPUTS: [Memory; 3] = [Memory::Single, Memory::TwoFrames, Memory::TwoFramesAndPush];

impl Encoder {
    fn live(
        &self,
    ) -> impl Env<Observation = View, Action = usize, Reward = f64, Error = arbolearn_envs::Error> + '_
    {
        task().with_memory(None, |last, feedback, obs| {
            let previous = last.zip(feedback).map(|(old, (a, _))| (old, *a));
            *last = Some(obs.state);
            self.encode(previous, &obs)
        })
    }

    fn relative_error(&self, holdout: &Replay<Sample>) -> Result<f64> {
        let mut error = 0.;
        let mut energy = 0.;
        for (previous, row) in stream(holdout) {
            let obs = &row.observation;
            let next = displacement(obs.state, row.next.observation.state);
            let prediction = self
                .predictor
                .predict(self.memory.features(previous, obs.state));
            for (y, y_hat) in next.into_iter().zip(prediction) {
                error += (y_hat - y).powi(2);
                energy += y * y;
            }
        }
        if energy == 0. {
            return Err("empty holdout motion".into());
        }
        Ok((error / energy).sqrt())
    }
}

#[derive(Clone, Copy, Debug)]
enum Control {
    Direct,
    Lookahead,
    Search(u32),
}
const CONTROLS: [Control; 4] = [
    Control::Direct,
    Control::Lookahead,
    Control::Search(8),
    Control::Search(32),
];

fn play(
    encoder: &Encoder,
    model: &Forecast,
    control: Control,
    seed: u64,
    n: usize,
) -> Result<(Report, usize)> {
    let mut evaluations = 0;
    let mut predictor = Deterministic::new(
        GAMMA,
        |s, a| {
            evaluations += 1;
            model.step(s, a)
        },
        |obs| 0.5 * (model.q(obs.state, 0) + model.q(obs.state, 1)),
    )?;
    let env = encoder.live();
    let report = match control {
        Control::Direct => model.score(env, Greedy, seed, n)?,
        Control::Lookahead => evaluate(
            env,
            &mut OneStep::new(&mut predictor),
            seed,
            n,
            CartPole::LIMIT,
        )?,
        Control::Search(visits) => {
            let mut planner = Planner::new(predictor, visits);
            planner.spec.noise = Noise::Zero;
            evaluate(env, &mut planner.recurrent(), seed, n, CartPole::LIMIT)?
        }
    };
    Ok((report, evaluations))
}

pub(super) fn run(confirm: bool) -> Result<()> {
    let (first, seeds, start, trials) = if confirm {
        (5000, 32, 62131, 64)
    } else {
        (4000, 8, 71127, 24)
    };
    let holdout = record(81247, 2048)?;
    println!("{seeds} training seeds from {first}, {trials} starts from {start}");
    for input in INPUTS {
        let mut results = CONTROLS.map(|_| (Vec::new(), Vec::new(), 0., 0.));
        let mut error = Vec::new();
        for seed in first..first + seeds {
            let rows = record(seed, 8192)?;
            let encoder = Encoder::fit(&rows, input)?;
            error.push(encoder.relative_error(&holdout)?);
            let model = encoder.planning_model(&rows)?;
            let mut baseline = None;
            for (treatment, (scores, gains, calls, steps)) in CONTROLS.into_iter().zip(&mut results)
            {
                let (report, count) = play(&encoder, &model, treatment, start, trials)?;
                *calls += count as f64;
                *steps += report.mean_length() * trials as f64;
                scores.push(report.mean_reward());
                let direct = baseline.get_or_insert_with(|| report.clone());
                gains.push(report.paired_rewards(direct)?.mean_delta);
            }
        }
        println!(
            "{input:?} held-out relative displacement error {:.4}",
            mean_sd(&error).0
        );
        for (control, (scores, gains, calls, steps)) in CONTROLS.into_iter().zip(results) {
            let (mean, sd) = mean_sd(&scores);
            let (gain, spread) = mean_sd(&gains);
            let se = spread / (seeds as f64).sqrt();
            println!(
                "{input:?} {control:?}, score {mean:.2}, SD {sd:.2}, paired vs direct {gain:+.2}, SE {se:.2}, simulated calls per move {:.3}",
                calls / steps
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arbolearn::rl::Runner;

    #[test]
    fn offline_and_online_encodings_agree_through_physical_failures() -> Result<()> {
        let rows = record(42, 256)?;
        let encoder = Encoder::fit(&rows, Memory::TwoFramesAndPush)?;
        let mut live = Runner::new(encoder.live(), 42);
        let mut starts = 0;
        for (previous, row) in stream(&rows) {
            let mut fixed = |_: &View, _: &mut Rng| Ok::<_, Infallible>(Decision::new(row.action));
            let result = live.step(&mut fixed)?;
            starts += usize::from(previous.is_none());
            assert_eq!(
                result.observation,
                encoder.encode(previous, &row.observation)
            );
            assert_eq!(result.next.end, row.next.end);
            assert_eq!(
                result.next.observation,
                encoder.encode(
                    Some((row.observation.state, row.action)),
                    &row.next.observation
                )
            );
        }
        assert!(starts > 2);
        Ok(())
    }

    #[test]
    fn a_recorded_push_predicts_motion_better_than_two_frames_alone() -> Result<()> {
        let rows = record(123, 2048)?;
        let check = record(987, 1024)?;
        let errors = INPUTS.map(|memory| {
            Encoder::fit(&rows, memory)
                .and_then(|e| e.relative_error(&check))
                .unwrap()
        });
        assert!(errors[2] < errors[1] * 0.1, "{errors:?}");
        Ok(())
    }
}
