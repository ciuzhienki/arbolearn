//! Intervene on the transition fit without changing the search prior
//! or the leaf predictions. Every learned model uses the same samples.

use super::*;
use crate::cart_model::{changes, features};

#[path = "feedback.rs"]
pub(crate) mod feedback;

#[derive(Clone, Copy)]
pub(super) enum Motion<'a> {
    Fitted(&'a Forecast),
    Restricted(&'a Linear<7, 4>),
    Exact,
}

impl Motion<'_> {
    pub(super) fn step(
        self,
        state: &State,
        action: usize,
    ) -> std::result::Result<Step<View>, &'static str> {
        match self {
            Self::Fitted(model) => model.step(state, action),
            Self::Exact => physics(state, action),
            Self::Restricted(model) => {
                if action > 1 {
                    return Err("invalid push");
                }
                let delta = model.predict(basis(features(*state, action)));
                Forecast::advance(*state, delta)
            }
        }
    }
}

// Absolute horizontal position affects termination but not acceleration.
// Odd powers respect reflection of the state and reversal of the push.
fn basis([_, v, a, w, u]: [f64; 5]) -> [f64; 7] {
    [v, a, w, u, a * a * a, a * a * u, a * w * w]
}

#[derive(Clone, Copy, Debug)]
enum Structure {
    Translation,
    Local,
    Cubic,
}

impl Structure {
    fn fit(self, rows: &[Row]) -> Result<Linear<7, 4>> {
        let acceleration = [false, true, false, true];
        let cubic = if matches!(self, Self::Cubic) {
            acceleration
        } else {
            [false; 4]
        };
        // Columns are displacement, velocity change, angular displacement
        // and angular velocity change. Learn even the two integration rates.
        let mut support = [
            [true, false, false, false],
            acceleration,
            [false, false, true, false],
            acceleration,
            cubic,
            cubic,
            cubic,
        ];
        if matches!(self, Self::Translation) {
            support[..4].fill([true; 4]);
        }
        Ok(Linear::fit_masked(
            changes(rows).map(|(x, y)| (basis(x), y)),
            1e-6,
            support,
        )?)
    }
}

pub(crate) fn run(train: u64, start: u64, budget: u32, trials: usize, steps: usize) -> Result<()> {
    if budget == 0 || trials == 0 || steps == 0 {
        return Err("expected positive visits, trials and transitions".into());
    }
    let rows = collect(train, steps)?;
    let model = augment(&Forecast::fit(&rows)?, &rows)?;
    let base = Controller::new(&model);
    let test = collect(start.wrapping_add(823153), 4096)?;
    let check = |name: &str, controller: Controller<'_>| -> Result<()> {
        let (v, w, bad) = Forecast::motion_errors(&test, |s, a| controller.motion.step(s, a))?;
        let m = controller.evaluate(budget, start, trials)?;
        println!(
            "motion {name} train {train} start {start} budget {budget} trials {trials} rows {steps} score {:.6} rail {} pole {} velocity {v:.9} rotation {w:.9} boundary {bad}",
            m.score, m.rail, m.pole,
        );
        Ok(())
    };
    check("Base", base)?;
    check(
        "Depth",
        Controller {
            horizon: NonZeroU32::new(8),
            ..base
        },
    )?;
    for kind in [Structure::Translation, Structure::Local, Structure::Cubic] {
        let learned = kind.fit(&rows)?;
        check(
            &format!("{kind:?}"),
            Controller {
                motion: Motion::Restricted(&learned),
                ..base
            },
        )?;
    }
    Ok(())
}

#[test]
fn learned_displacements_are_translation_invariant_and_odd() -> Result<()> {
    let rows = collect(131028, 128)?;
    for kind in [Structure::Translation, Structure::Local, Structure::Cubic] {
        let model = kind.fit(&rows)?;
        let delta = |state, action| model.predict(basis(features(state, action)));
        for row in &rows {
            let [x, v, angle, w] = row.observation.state;
            let before = delta([x, v, angle, w], row.action);
            assert_eq!(before, delta([x + 2., v, angle, w], row.action));
            assert_eq!(
                before.map(|y| -y),
                delta([-x, -v, -angle, -w], 1 - row.action)
            );
        }
        let motion = Motion::Restricted(&model);
        assert!(motion.step(&[0.; 4], 2).is_err());
        assert_eq!(motion.step(&[2.5, 0., 0., 0.], 1)?.end, End::Terminated);
    }
    Ok(())
}
