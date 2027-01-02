//! Use only the local derivative of the learned motion and the two termination limits. The searched transitions keep the nonlinear terms. The environment pays one per step. Only the explicit stage-cost experiment changes the planner's immediate rewards.

use super::*;
use arbolearn::rl::linear::regulator::{Feedback, Quadratic, Regulator};
use arbolearn::rl::planning::{Survival, SurvivalCheck, SurvivalGuard};

type Law = Feedback<4, 1>;

#[path = "stabilization.rs"]
mod stabilization;
use stabilization::{Estimate, Reading, Stage};

fn local(model: &Linear<7, 4>) -> Result<Law> {
    // Rows of the displacement fit are v, angle, omega, u, then three cubic terms with zero derivative at the equilibrium.
    let &[v, a, w, u, ..] = model.weights();
    let mut drift = [[0.; 4], v, a, w];
    for (i, row) in drift.iter_mut().enumerate() {
        *row.get_mut(i).ok_or("missing coordinate")? += 1.;
    }
    let target = Quadratic::diagonal([
        1. / 2.4_f64.powi(2),
        0.,
        1. / 12_f64.to_radians().powi(2),
        0.,
    ])?;
    let model = Regulator::new(
        Linear::from_weights(drift)?,
        Linear::from_weights([u])?,
        target.clone(),
        [0.25],
        GAMMA,
    )?;
    Ok(model.plan(NonZeroU32::new(200).ok_or("zero horizon")?, &target)?)
}

fn score(law: &Law, state: State, action: usize) -> f64 {
    let push = if action == 0 { -1. } else { 1. };
    -law.extra(state.map(f64::from), [push])
}

fn direct(law: &Law, reset: Start, start: u64, trials: usize) -> Result<Metrics> {
    let mut policy =
        |obs: &View, _: &mut Rng| -> Result<_> { Ok(Decision::new(push(law, obs.state))) };
    reset.score(&mut policy, start, trials)
}

#[derive(Debug, Clone, Copy)]
enum Use {
    Prior,
    Leaf,
    Both,
}

impl Use {
    fn evaluate(
        self,
        rule: &Law,
        controller: Controller<'_>,
        budget: u32,
        start: u64,
        trials: usize,
    ) -> Result<Metrics> {
        controller.play(self.guide(rule, controller)?, budget, start, trials)
    }

    fn guide<'a>(
        self,
        rule: &'a Law,
        controller: Controller<'a>,
    ) -> Result<impl Model<State, usize, Utility = f64, Handle = State> + 'a> {
        self.guide_with(rule, controller, |cost| Estimate::Clipped.value(cost))
    }

    fn guide_with<'a>(
        self,
        rule: &'a Law,
        controller: Controller<'a>,
        estimate: impl Fn(f64) -> f64 + 'a,
    ) -> Result<impl Model<State, usize, Utility = f64, Handle = State> + 'a> {
        self.guide_stage(rule, controller, estimate, Stage::None)
    }

    fn guide_stage<'a>(
        self,
        rule: &'a Law,
        controller: Controller<'a>,
        estimate: impl Fn(f64) -> f64 + 'a,
        stage: Stage,
    ) -> Result<impl Model<State, usize, Utility = f64, Handle = State> + 'a> {
        let dynamics = Deterministic::new(
            GAMMA,
            move |s, a| {
                let mut edge = controller.motion.step(s, a)?;
                edge.reward -= stage.cost(*s);
                Ok::<_, &'static str>(edge)
            },
            move |obs| {
                if matches!(self, Self::Prior) {
                    mean_value(controller.leaf, obs.state)
                } else {
                    // Treat a positive stabilization cost as a deficit from the infinite-horizon survival value.
                    let cost = rule.value().cost(obs.state.map(f64::from));
                    estimate(cost)
                }
            },
        )?;
        let guided = Guided::new(dynamics, Boltzmann::new(1.)?, move |s, _, a| {
            if matches!(self, Self::Leaf) {
                controller.prior.q(*s, a)
            } else {
                score(rule, *s, a)
            }
        })
        .with_interior_rule(Boltzmann::new(4.)?);
        Ok(guided)
    }
}

// Use the training seed for collection and the evaluation seed for paired resets.
#[derive(Clone, Copy)]
pub(crate) struct Panel {
    pub(crate) train: u64,
    pub(crate) start: u64,
    pub(crate) budget: u32,
    pub(crate) trials: usize,
    pub(crate) steps: usize,
}

struct Fitted {
    model: Forecast,
    motion: Linear<7, 4>,
    law: Law,
}

impl Fitted {
    fn cubic(&self, start: Start) -> Controller<'_> {
        Controller {
            motion: Motion::Restricted(&self.motion),
            start,
            ..Controller::new(&self.model)
        }
    }
}

impl Panel {
    fn fit(self) -> Result<Fitted> {
        if self.budget == 0 || self.trials == 0 || self.steps == 0 {
            return Err("expected positive visits, trials and transitions".into());
        }
        let rows = collect(self.train, self.steps)?;
        let model = augment(&Forecast::fit(&rows)?, &rows)?;
        let motion = Structure::Cubic.fit(&rows)?;
        let law = local(&motion)?;
        Ok(Fitted { model, motion, law })
    }

    fn report(self, tag: &str, name: &str, data: Metrics) {
        let Self {
            train,
            start,
            budget,
            trials,
            steps,
        } = self;
        println!(
            "{tag} {name} train {train} start {start} budget {budget} trials {trials} rows {steps} score {:.6} rail {} pole {}",
            data.score, data.rail, data.pole,
        );
    }
}

const CHECK_DEPTH: u32 = 12;
const CHECK_BUDGET: u32 = 256;
const CHECK_COST: u32 = 16;

fn check(depth: u32, budget: u32) -> Result<SurvivalGuard> {
    Ok(SurvivalGuard {
        horizon: NonZeroU32::new(depth).ok_or("empty horizon")?,
        budget,
    })
}

pub(crate) fn run(panel: Panel, recovery: bool) -> Result<()> {
    let Panel {
        budget,
        start,
        trials,
        ..
    } = panel;
    let fitted = panel.fit()?;
    let law = &fitted.law;
    let (tag, reset) = if recovery {
        ("recovery", Start::Recovery)
    } else {
        ("feedback", Start::Standard)
    };
    let base = Controller {
        start: reset,
        ..Controller::new(&fitted.model)
    };
    let cubic = fitted.cubic(reset);
    let report = |name: &str, data| panel.report(tag, name, data);
    report("Direct", direct(law, reset, start, trials)?);
    report("Base", base.evaluate(budget, start, trials)?);
    report("Cubic", cubic.evaluate(budget, start, trials)?);
    for use_case in [Use::Prior, Use::Leaf, Use::Both] {
        report(
            &format!("{use_case:?}"),
            use_case.evaluate(law, cubic, budget, start, trials)?,
        );
    }
    report(
        "Plain",
        Use::Both.evaluate(law, base, budget, start, trials)?,
    );
    report(
        "Depth",
        Use::Both.evaluate(
            law,
            Controller {
                horizon: NonZeroU32::new(8),
                ..cubic
            },
            budget,
            start,
            trials,
        )?,
    );
    Ok(())
}

#[test]
fn rounding_the_unconstrained_action_minimizes_the_two_push_costs() -> Result<()> {
    let rows = collect(131017, 128)?;
    let law = local(&Structure::Cubic.fit(&rows)?)?;
    for row in &rows {
        let s = row.observation.state;
        let [u] = law.actor().predict(s.map(f64::from));
        assert_eq!(u > 0., score(&law, s, 1) > score(&law, s, 0));
        assert_eq!(score(&law, s, 1), score(&law, s.map(|v| -v), 0));
    }
    Ok(())
}

fn push(law: &Law, state: State) -> usize {
    let [u] = law.actor().predict(state.map(f64::from));
    usize::from(u > 0.)
}

fn ordered<'a>(
    law: &'a Law,
    motion: Motion<'a>,
) -> impl Fn(&State, usize) -> std::result::Result<Step<View>, &'static str> + Copy + 'a {
    move |state, action| {
        let mut result = motion.step(state, action)?;
        if !result.end.done() && push(law, result.observation.state) == 1 {
            result.observation.actions.reverse();
        }
        Ok(result)
    }
}

#[path = "continuation.rs"]
mod continuation;
#[path = "follow.rs"]
mod follow;
#[path = "fortify.rs"]
mod fortify;

#[path = "feedback/guard.rs"]
mod guard;
pub(crate) use guard::{GuardStudy, guard};
#[path = "feedback/trace.rs"]
mod trace;
pub(crate) use trace::{Trace, trace};
