//! Compare the ordering induced by several bounded leaf estimates.
//! The prior, transition function, discount and stopping rule stay fixed.
use super::*;
use arbolearn::root::{PriorUpdate, Rule, TreePolicy, TreeReadout, TreeRule};
use std::cell::Cell;

#[derive(Debug, Clone, Copy)]
pub(super) enum Estimate {
    Clipped,
    Taper(f64),
    Quarter,
    Steep,
    Rational,
    Exponential,
    Rounded,
}

impl Estimate {
    pub(super) fn value(self, cost: f64) -> f64 {
        let ceiling = 1. / (1. - GAMMA);
        let span = ceiling - 1.;
        let cost = cost.max(0.);
        match self {
            Self::Clipped => (ceiling - cost).max(1.),
            Self::Taper(width) => {
                // Keep the linear estimate all the way to the last
                // `width` steps. Join it with matching slope and value
                // to a positive tail even for a very costly state.
                let excess = cost - (span - width);
                if excess <= 0. {
                    ceiling - cost
                } else {
                    1. + width / (1. + excess / width)
                }
            }
            Self::Quarter => (ceiling - cost * 0.25).max(1.),
            Self::Steep => (ceiling - cost * 4.).max(1.),
            // Both have slope -1 and the same value at the origin.
            Self::Rational => 1. + span / (1. + cost / span),
            Self::Exponential => 1. + span * (-cost / span).exp(),
            // Round just the corner near the floor using a softplus.
            // The numerator's exponential is bounded above by exp(8).
            Self::Rounded => {
                let soft = |x: f64| (8. * x).exp().ln_1p();
                1. + span * (soft(1. - cost / span) / soft(1.))
            }
        }
    }
}

const ESTIMATES: [Estimate; 6] = [
    Estimate::Clipped,
    Estimate::Quarter,
    Estimate::Steep,
    Estimate::Rational,
    Estimate::Exponential,
    Estimate::Rounded,
];

pub(super) const TAILS: [(&str, Estimate); 6] = [
    ("Clipped", Estimate::Clipped),
    ("Taper4", Estimate::Taper(4.)),
    ("Taper12", Estimate::Taper(12.)),
    ("Taper24", Estimate::Taper(24.)),
    ("Taper48", Estimate::Taper(48.)),
    ("Rational", Estimate::Rational),
];

#[test]
fn the_taper_only_changes_high_cost_states() {
    let span = 1. / (1. - GAMMA) - 1.;
    for (_, tail) in TAILS {
        let Estimate::Taper(width) = tail else {
            continue;
        };
        let join = span - width;
        for cost in [0., join / 2., join] {
            assert_eq!(tail.value(cost), Estimate::Clipped.value(cost));
        }
        let delta = 1e-5;
        let slope = (tail.value(join + delta) - tail.value(join)) / delta;
        assert!((slope + 1.).abs() < delta);
        let mut prev = tail.value(join);
        for cost in [span, span + 1., span * 3., 1e6, f64::MAX] {
            let next = tail.value(cost);
            assert!((1. ..prev).contains(&next));
            prev = next;
        }
    }
}

pub(super) fn study(
    law: &Law,
    cubic: Controller<'_>,
    budget: u32,
    start: u64,
    trials: usize,
    report: impl Fn(&str, Metrics),
) -> Result<()> {
    for estimate in ESTIMATES {
        let counts = Cell::new((0_u64, 0_u64, 0_u64));
        let model = Use::Both.guide_with(law, cubic, |cost| {
            let v = estimate.value(cost);
            let (n, floor, high) = counts.get();
            counts.set((
                n + 1,
                floor + u64::from(v == 1.),
                high + u64::from(Estimate::Clipped.value(cost) == 1.),
            ));
            v
        })?;
        let metrics = cubic.play(model, budget, start, trials)?;
        let name = format!("{estimate:?}");
        report(&name, metrics);
        let (n, floor, high) = counts.get();
        println!("estimates {name} budget {budget} samples {n} floor {floor} high {high}");
    }
    Ok(())
}

#[test]
fn stabilization_values_preserve_the_survival_bounds() {
    let ceiling = 1. / (1. - GAMMA);
    for estimate in ESTIMATES {
        let mut last = ceiling;
        for cost in [0., 0.001, 1., 10., 90., 99., 200., 1e6, f64::MAX] {
            let value = estimate.value(cost);
            assert!((1. ..=last).contains(&value), "{estimate:?} at {cost}");
            if cost == 0. {
                assert_eq!(value, ceiling);
            }
            last = value;
        }
    }
    assert_eq!(Estimate::Clipped.value(100.), Estimate::Clipped.value(200.));
    for estimate in [Estimate::Rational, Estimate::Exponential, Estimate::Rounded] {
        assert!(estimate.value(100.) > estimate.value(200.));
    }
}

pub(super) fn window(weight: f64, depth: Option<NonZeroU32>) -> TreeReadout {
    let rule = TreeRule::from(Rule::GREEDY)
        .with_prior_coverage()
        .with_trace_decay(weight);
    TreeReadout::prior(depth.map_or(rule, |d| rule.with_horizon(d)), 1.)
}

pub(super) fn covered(weight: f64) -> TreeReadout {
    window(weight, None)
}

// Vary only the confidence in the deeper return. Keep both the root
// update and the prior mass test the same, even at zero weight.
pub(super) fn decays() -> [(&'static str, TreeReadout); 6] {
    [
        ("Leaf", covered(0.)),
        ("Half", covered(0.5)),
        ("FiveEighths", covered(0.625)),
        ("ThreeQuarters", covered(0.75)),
        ("SevenEighths", covered(0.875)),
        ("Full", covered(1.)),
    ]
}

pub(super) fn limited(depth: NonZeroU32) -> TreeReadout {
    window(1., Some(depth))
}

// Stop the read, not the simulations. The full allocation is still
// visible to the survival check and to the prior coverage calculation.
pub(super) fn horizons() -> [(&'static str, TreeReadout); 10] {
    [
        ("H1", 1),
        ("H2", 2),
        ("H3", 3),
        ("H4", 4),
        ("H6", 6),
        ("H8", 8),
        ("H12", 12),
        ("H16", 16),
        ("H24", 24),
        ("All", 0),
    ]
    .map(|(name, depth)| {
        let reader = NonZeroU32::new(depth).map_or_else(|| covered(1.), limited);
        (name, reader)
    })
}

// Absolute returns at different depths include different amounts of
// accumulated reward. Compare the loss against each depth's own winner.
#[derive(Clone, Copy)]
pub(super) enum Reading {
    Single(TreeReadout),
    Joint(Consensus),
}

#[derive(Clone, Copy)]
pub(super) struct Consensus {
    depths: [u32; 3],
    worst: bool,
    scale: f64,
}

impl Consensus {
    pub(super) const CENTER: Self = Self {
        depths: [6, 4, 8],
        worst: false,
        scale: 1.,
    };

    pub(super) fn rules(self) -> [TreeRule; 3] {
        self.depths
            .map(|depth| window(1., NonZeroU32::new(depth)).interior())
    }

    pub(super) fn reader(self) -> impl arbolearn::search::TreeReader + Copy {
        let rules = self.rules();
        arbolearn::search::TreeSelector::new(rules, PriorUpdate::new(self.scale), move |row| {
            let [x, y, z] = row.values;
            if self.worst {
                x.min(y).min(z)
            } else {
                // Median of the three signed differences from the best.
                x.min(y).max(x.max(y).min(z))
            }
        })
        .relative_to_best()
    }
}

pub(super) fn joint() -> impl Iterator<Item = (&'static str, Reading)> {
    let center = Consensus::CENTER.depths;
    let wide = [6, 3, 12];
    [
        ("H6", [6; 3], false, 1.),
        ("H6Cool", [6; 3], false, 0.875),
        ("H6Warm", [6; 3], false, 1.125),
        ("Worst", center, true, 1.),
        ("Median", center, false, 1.),
        ("WorstWide", wide, true, 1.),
        ("MedianWide", wide, false, 1.),
        ("MedianWideCool", wide, false, 0.875),
    ]
    .into_iter()
    .map(|(name, depths, worst, scale)| {
        (
            name,
            Reading::Joint(Consensus {
                depths,
                worst,
                scale,
            }),
        )
    })
}

pub(super) fn selected() -> [(&'static str, TreeReadout); 3] {
    let prior = TreeRule::from(PriorUpdate::new(0.));
    [
        ("InteriorPrior", TreePolicy::new(prior, Rule::Argmax).into()),
        ("PriorCovered", covered(1.)),
        ("PriorShort", covered(0.5)),
    ]
}

// Preserve the allocation, model, horizon and fitted weights. Each
// policy still interacts with the environment after its first choice.
pub(super) fn readouts(
    law: &Law,
    cubic: Controller<'_>,
    budget: u32,
    start: u64,
    trials: usize,
    report: impl Fn(&str, Metrics),
) -> Result<()> {
    use arbolearn::rl::planning::Play;

    report(
        "Search",
        Use::Both.evaluate(law, cubic, budget, start, trials)?,
    );
    let greedy = TreeRule::from(Rule::GREEDY);
    let visits = TreeRule::from(Rule::Visits);
    let covered = greedy.with_prior_coverage();
    let mode = |rule| TreeReadout::from(TreePolicy::new(rule, Rule::Argmax));
    for (name, reader) in [
        ("Mean", mode(visits)),
        ("Best", mode(greedy)),
        ("Predicted", TreePolicy::PREDICTED.into()),
        ("Covered", mode(covered)),
        ("RootPrior", TreeReadout::prior(visits, 1.)),
        ("PriorBest", TreeReadout::prior(greedy, 1.)),
        ("PriorDeep", TreeReadout::prior(covered, 4.)),
    ]
    .into_iter()
    .chain(selected())
    {
        let mut planner = Planner::new(Use::Both.guide(law, cubic)?, budget);
        planner.spec.noise = Noise::Zero;
        planner.play = Play::Mode;
        let mut policy = planner.recurrent().with_tree_policy(reader);
        let result = cubic.start.score(&mut policy, start, trials)?;
        report(name, result);
    }
    Ok(())
}

// A pure survival backup treats every successful simulated step as
// interchangeable. The leaf instead estimates a discounted sum of
// state and control costs. Restore part or all of that sum to examine
// which missing terms change the budget response.
#[derive(Clone, Copy)]
pub(super) enum Stage {
    None,
    Control,
    Position,
    Angle,
    State,
    Full(f64),
    Capped,
}

pub(super) const STAGES: [(&str, Stage); 9] = [
    ("Survival", Stage::None),
    ("Control", Stage::Control),
    ("Position", Stage::Position),
    ("Angle", Stage::Angle),
    ("State", Stage::State),
    ("Quarter", Stage::Full(0.25)),
    ("Half", Stage::Full(0.5)),
    ("Full", Stage::Full(1.)),
    ("Capped", Stage::Capped),
];

impl Stage {
    pub(super) fn cost(self, [x, _, angle, _]: State) -> f64 {
        let x = (f64::from(x) / 2.4).powi(2);
        let angle = (f64::from(angle) / 12_f64.to_radians()).powi(2);
        // Either action has unit magnitude in the local control model.
        let u = 0.25;
        match self {
            Self::None => 0.,
            Self::Control => u,
            Self::Position => x,
            Self::Angle => angle,
            Self::State => x + angle,
            Self::Full(k) => k * (x + angle + u),
            Self::Capped => (x + angle + u).min(1.),
        }
    }
}

#[test]
fn stage_cost_uses_the_local_quadratic_units_at_the_parent() {
    let s = [1.2, -3., 6_f32.to_radians(), 2.];
    let cost = Stage::Full(1.).cost(s);
    assert!((cost - 0.75).abs() < 1e-6);
    assert_eq!(Stage::None.cost(s), 0.);
    assert_eq!(cost, Stage::State.cost(s) + Stage::Control.cost(s));
    assert_eq!(Stage::Capped.cost([2., 0., 0.2, 0.]), 1.);
    for (_, stage) in STAGES {
        assert_eq!(stage.cost(s), stage.cost(s.map(|v| -v)));
    }
}
