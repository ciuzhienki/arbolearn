//! Compare deterministic search recommendations before the first disagreement and cross both continuations after it.

use super::*;
use arbolearn::rl::EpisodeStart;
use std::{cell::RefCell, collections::HashMap};

#[path = "diagnostics.rs"]
mod diagnostics;

type Tree = ModelSearch<State, usize, f64>;
type Allocation = (Estimate, u32, Tree);

#[derive(Clone, Copy)]
pub(crate) enum Trace {
    Visits,
    Guard,
    Decay(f64, Option<NonZeroU32>),
    Horizon(NonZeroU32),
    Consensus { taper: Option<f64>, budgets: bool },
}

#[derive(Debug, Clone, Copy)]
struct ReviewedPush {
    choice: usize,
    evidence: Option<SurvivalCheck<usize>>,
    q: [f64; 2],
    weight: [f64; 2],
}

impl ReviewedPush {
    fn action(self) -> usize {
        self.evidence.map_or(self.choice, |check| check.action)
    }

    fn read(
        tree: &Tree,
        reader: impl arbolearn::search::TreeReader,
        risk: bool,
        law: &Law,
        motion: Motion<'_>,
    ) -> Result<Self> {
        let row = tree.outcome().evaluate_tree(reader)?;
        let mut q = [0.; 2];
        let mut weight = [0.; 2];
        for (branch, w) in row.slots() {
            *q.get_mut(branch.action).ok_or("invalid push")? = branch.value;
            *weight.get_mut(branch.action).ok_or("invalid push")? = w;
        }
        let k = arbolearn::root::Selection::mode(row.slots().map(|(_, w)| w))
            .ok_or("missing recommendation")?;
        let choice = row.slots().nth(k).ok_or("missing branch")?.0.action;
        let evidence = if risk {
            let guard = check(CHECK_DEPTH, CHECK_BUDGET)?;
            Some(
                guard
                    .compare_all(tree, choice, ordered(law, motion))
                    .map_err(|e| e.to_string())?
                    .0,
            )
        } else {
            None
        };
        Ok(Self {
            choice,
            evidence,
            q,
            weight,
        })
    }

    fn summary(self) -> String {
        let margin = |vals: [f64; 2]| vals[1] - vals[0];
        format!(
            "pick={} final={} dq={} dp={} review={:?}",
            self.choice,
            self.action(),
            margin(self.q),
            margin(self.weight),
            self.evidence
        )
    }
}

enum Fork {
    Reviewed([ReviewedPush; 2], Option<Box<[Allocation; 2]>>),
    Visits([DecisionScores; 2]),
    Guard(usize, SurvivalCheck<usize>, Vec<usize>),
}

impl Fork {
    fn actions(&self) -> [usize; 2] {
        match self {
            Self::Reviewed(pair, _) => pair.map(ReviewedPush::action),
            Self::Visits(scores) => scores.map(|s| s.action),
            Self::Guard(original, check, _) => [*original, check.action],
        }
    }
}

struct Trial {
    prefix: usize,
    steps: [[usize; 2]; 2],
    fork: Option<(View, [f64; 4], Fork)>,
}

struct Comparison<'a> {
    law: &'a Law,
    cubic: Controller<'a>,
    study: Trace,
    budget: u32,
    contrast: Option<[(Estimate, u32); 2]>,
}

impl<'a> Comparison<'a> {
    fn new(fit: &'a Fitted, study: Trace, budget: u32) -> Result<Self> {
        let contrast = match study {
            Trace::Consensus { taper, budgets } => {
                let high = match taper {
                    Some(width) if width > 0. && width <= 1. / (1. - GAMMA) - 1. => {
                        Estimate::Taper(width)
                    }
                    Some(_) => {
                        return Err("expected a positive taper within the return span".into());
                    }
                    None => Estimate::Clipped,
                };
                let (low, visits) = if budgets {
                    (high, budget / 2)
                } else {
                    (Estimate::Clipped, budget)
                };
                Some([(low, visits), (high, budget)])
            }
            _ => None,
        };

        Ok(Self {
            law: &fit.law,
            cubic: fit.cubic(Start::Recovery),
            study,
            budget,
            contrast,
        })
    }

    fn recommend(&self, obs: &View) -> Result<Fork> {
        let Self {
            law,
            cubic,
            budget,
            study,
            contrast,
        } = *self;
        let search = |n| guided_tree(Use::Both.guide(law, cubic)?, obs, n, None, None);
        let risk = || law.value().cost(obs.state.map(f64::from)) >= f64::from(CHECK_COST);
        match study {
            Trace::Decay(lambda, limit) => {
                let reader = stabilization::window(lambda, limit);
                let verify = risk();
                let review = |n| ReviewedPush::read(&search(n)?, reader, verify, law, cubic.motion);
                Ok(Fork::Reviewed([review(budget / 2)?, review(budget)?], None))
            }
            Trace::Horizon(depth) => {
                let tree = search(budget)?;
                let verify = risk();
                let review = |reader| ReviewedPush::read(&tree, reader, verify, law, cubic.motion);
                Ok(Fork::Reviewed(
                    [
                        review(stabilization::limited(depth))?,
                        review(stabilization::covered(1.))?,
                    ],
                    None,
                ))
            }
            Trace::Consensus { taper, budgets } => {
                let [low, high] = contrast.ok_or("missing consensus settings")?;
                let build = |(estimate, n): (Estimate, u32)| {
                    let model = Use::Both.guide_with(law, cubic, move |c| estimate.value(c))?;
                    guided_tree(model, obs, n, None, None)
                };
                let verify = risk();
                let joint = |tree: &Tree| {
                    ReviewedPush::read(
                        tree,
                        stabilization::Consensus::CENTER.reader(),
                        verify,
                        law,
                        cubic.motion,
                    )
                };
                let right = build(high)?;
                if taper.is_none() && !budgets {
                    let depth = NonZeroU32::new(6).ok_or("empty depth")?;
                    let limited = ReviewedPush::read(
                        &right,
                        stabilization::limited(depth),
                        verify,
                        law,
                        cubic.motion,
                    )?;
                    return Ok(Fork::Reviewed([limited, joint(&right)?], None));
                }
                let left = build(low)?;
                let pair = [joint(&left)?, joint(&right)?];
                // Keep the actual allocations only at disagreements. The diagnostic can reread handles after the episode without launching two extra searches.
                let trees = (pair[0].action() != pair[1].action())
                    .then(|| Box::new([(low.0, low.1, left), (high.0, high.1, right)]));
                Ok(Fork::Reviewed(pair, trees))
            }
            Trace::Guard => {
                let tree = search(budget)?;
                let pick = tree.outcome().played_action().ok_or("missing action")?;
                let (checked, path) = check(CHECK_DEPTH, CHECK_BUDGET)?
                    .compare_with_witness(
                        &tree,
                        pick,
                        push(law, obs.state),
                        ordered(law, cubic.motion),
                    )
                    .map_err(|e| e.to_string())?;
                Ok(Fork::Guard(pick, checked, path))
            }
            Trace::Visits => Ok(Fork::Visits([
                read_scores(&search(budget / 4)?, budget / 4)?,
                read_scores(&search(budget)?, budget)?,
            ])),
        }
    }

    fn trial(&self, episode: EpisodeStart) -> Result<Trial> {
        // Repeated states after branching need only their two actions. The first disagreement is necessarily a cache miss and owns the evidence.
        let cache = RefCell::new(HashMap::new());
        let mut state = None;
        let crossed = episode.inspect_fork(
            self.cubic.start.environment(),
            |obs: &View, _: &mut Rng| -> Result<_> {
                let k = obs.state.map(f32::to_bits);
                let mut cache = cache.borrow_mut();
                if let Some(&action) = cache.get(&k) {
                    return Ok(Decision { action, info: None });
                }
                let detail = self.recommend(obs)?;
                let action = detail.actions();
                cache.insert(k, action);
                Ok(Decision {
                    action,
                    info: Some(detail),
                })
            },
            CartPole::LIMIT,
            PartialEq::eq,
            |env| state = env.inner.state(),
        )?;
        let fork = match (crossed.fork, state) {
            (None, None) => None,
            (Some((obs, decision)), Some(exact)) if obs.state == exact.map(|x| x as f32) => Some((
                obs,
                exact,
                decision.info.ok_or("missing first disagreement")?,
            )),
            _ => return Err("inconsistent state at first disagreement".into()),
        };
        Ok(Trial {
            prefix: crossed.common_steps,
            steps: crossed
                .paths
                .map(|pair| pair.map(|path| path.episode.steps)),
            fork,
        })
    }
}

pub(crate) fn trace(panel: Panel, study: Trace) -> Result<()> {
    let Panel {
        train,
        start,
        budget,
        trials,
        steps,
    } = panel;
    if let Trace::Decay(weight, _) = study
        && !(0. ..=1.).contains(&weight)
    {
        return Err("expected a trace decay in [0, 1]".into());
    }
    if budget < 8 || !budget.is_multiple_of(8) || trials == 0 || steps == 0 {
        return Err(
            "expected a positive multiple of eight visits and positive trial and sample counts"
                .into(),
        );
    }
    let fit = panel.fit()?;
    let comparison = Comparison::new(&fit, study, budget)?;
    let label = match study {
        Trace::Consensus {
            taper: None,
            budgets: false,
        } => "consensus-trace depth 6".to_string(),
        Trace::Consensus {
            taper: None,
            budgets: true,
        } => "consensus-budget depth 6".to_string(),
        Trace::Consensus {
            taper: Some(width),
            budgets,
        } => {
            let kind = if budgets { "budget" } else { "trace" };
            format!("taper-{kind} width {width}")
        }
        Trace::Guard => "guard-trace".to_string(),
        Trace::Visits => "recovery-trace".to_string(),
        Trace::Horizon(depth) => format!("horizon-trace depth {depth}"),
        Trace::Decay(weight, None) => format!("decay-trace lambda {weight}"),
        Trace::Decay(weight, Some(limit)) => {
            format!("decay-trace lambda {weight} depth {limit}")
        }
    };

    for (trial, episode) in EpisodeStart::sequence(start).take(trials).enumerate() {
        let Trial {
            prefix,
            steps: [[low, later], [once, high]],
            fork,
        } = comparison.trial(episode)?;
        let fork = fork
            .map(|item| comparison.inspect(train, trial, prefix, item))
            .transpose()?;
        println!(
            "{label} train {train} start {start} budget {budget} trial {trial} prefix {prefix} low {low} once {once} later {later} high {high} fork {fork:?}",
        );
    }
    Ok(())
}

#[test]
fn longer_backup_alone_changes_the_recovery_after_34_common_steps() -> Result<()> {
    let panel = Panel {
        train: 235012,
        start: 36898039,
        budget: 128,
        trials: 2,
        steps: 128,
    };
    let fitted = panel.fit()?;
    let study = Trace::Horizon(NonZeroU32::new(6).ok_or("empty depth")?);
    let comparison = Comparison::new(&fitted, study, panel.budget)?;
    let episode = EpisodeStart::sequence(panel.start)
        .nth(1)
        .ok_or("missing reset")?;
    let result = comparison.trial(episode)?;
    assert_eq!(result.prefix, 34);
    assert_eq!(result.steps, [[500, 500], [500, 95]]);
    let Some((_, _, Fork::Reviewed([short, long], None))) = result.fork else {
        return Err("expected two readouts of one search".into());
    };
    assert_eq!([short.action(), long.action()], [1, 0]);
    for r in [short, long] {
        let evidence = r.evidence.ok_or("missing check")?;
        assert_eq!(evidence.recommended, Survival::Open);
        assert_eq!(evidence.reused, 12);
        assert_eq!(evidence.calls, 0);
    }
    Ok(())
}
