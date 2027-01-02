//! Compare verification triggers under matched budgets and episode starts.

use super::*;
use continuation::{Carry, Remainder};

/// Use the tree, the direct policy, or the cost of returning to equilibrium to decide where to spend simulator calls. None of these signals alone changes the selected action.
#[derive(Clone, Copy)]
enum Trigger {
    Disagree,
    Terminal,
    Either,
    Always,
    Cost(u32),
    CostOrDisagree(u32),
}

impl Trigger {
    fn name(self) -> String {
        match self {
            Self::Disagree => String::new(),
            Self::Terminal => "end".into(),
            Self::Either => "either".into(),
            Self::Always => "all".into(),
            Self::Cost(k) => format!("cost{k}-"),
            Self::CostOrDisagree(k) => format!("union{k}-"),
        }
    }

    fn active(
        self,
        disagree: bool,
        terminal: impl FnOnce() -> bool,
        cost: impl FnOnce() -> f64,
    ) -> bool {
        match self {
            Self::Disagree => disagree,
            Self::Terminal => terminal(),
            Self::Either => disagree || terminal(),
            Self::Always => true,
            Self::Cost(k) => cost() >= f64::from(k),
            Self::CostOrDisagree(k) => disagree || cost() >= f64::from(k),
        }
    }
}

pub(crate) enum GuardStudy {
    Taper,
    Consensus,
    Horizon,
    Rebase,
    Rollout,
    Cost,
    Decay,
    Follow,
    Select,
    Read,
    Leaf,
    Failure,
    Risk,
    Plan,
}

impl GuardStudy {
    pub(crate) fn parse(name: &str) -> Option<Self> {
        match name {
            "--recovery-rebase" => Some(Self::Rebase),
            "--recovery-rollout" => Some(Self::Rollout),
            "--recovery-guard" => Some(Self::Failure),
            "--recovery-risk" => Some(Self::Risk),
            "--recovery-plan" => Some(Self::Plan),
            "--recovery-leaf" => Some(Self::Leaf),
            "--recovery-follow" => Some(Self::Follow),
            "--recovery-cost" => Some(Self::Cost),
            "--recovery-decay" => Some(Self::Decay),
            "--recovery-taper" => Some(Self::Taper),
            "--recovery-consensus" => Some(Self::Consensus),
            "--recovery-horizon" => Some(Self::Horizon),
            "--recovery-select" => Some(Self::Select),
            "--recovery-read" => Some(Self::Read),
            _ => None,
        }
    }
}

// Each intervention names only the conditions it changes. The control also supplies the guard used in the independent crossed trace.
#[derive(Clone, Copy)]
struct Case {
    depth: u32,
    limit: u32,
    trigger: Trigger,
    mode: Carry,
    label: &'static str,
    reader: Option<Reading>,
    stage: Stage,
    estimate: Estimate,
}

const CONTROL: Case = Case {
    depth: CHECK_DEPTH,
    limit: CHECK_BUDGET,
    trigger: Trigger::Cost(CHECK_COST),
    mode: Carry::Discard,
    label: "",
    reader: None,
    stage: Stage::None,
    estimate: Estimate::Clipped,
};

impl GuardStudy {
    fn cases(self) -> Vec<Case> {
        use Trigger::{Always, Cost, CostOrDisagree, Disagree, Either, Terminal};
        let read = |(label, reader)| Case {
            label,
            reader: Some(reader),
            ..CONTROL
        };
        let single = |(name, reader)| read((name, Reading::Single(reader)));
        let mut cases = vec![CONTROL];
        match self {
            // The tree may see a terminal even when both controllers agree.
            Self::Failure => {
                return [
                    (1, 0, Disagree),
                    (4, 32, Disagree),
                    (8, 32, Disagree),
                    (8, 256, Disagree),
                    (12, 256, Disagree),
                    (12, 1024, Disagree),
                    (8, 256, Always),
                    (12, 256, Always),
                    (12, 256, Terminal),
                    (12, 256, Either),
                ]
                .map(|(depth, limit, trigger)| Case {
                    depth,
                    limit,
                    trigger,
                    ..CONTROL
                })
                .into();
            }
            Self::Risk => {
                return [
                    Always,
                    Either,
                    Cost(1),
                    Cost(4),
                    Cost(16),
                    Cost(64),
                    CostOrDisagree(16),
                    CostOrDisagree(64),
                ]
                .map(|trigger| Case { trigger, ..CONTROL })
                .into();
            }
            Self::Plan => cases.extend(
                [Carry::Commit, Carry::Check, Carry::Renew].map(|mode| Case { mode, ..CONTROL }),
            ),
            Self::Select => {
                // Cross each reader with the presence of the same check.
                for item in stabilization::selected() {
                    let checked = single(item);
                    cases.extend([
                        Case {
                            limit: 0,
                            ..checked
                        },
                        checked,
                    ]);
                }
            }
            Self::Decay => cases.extend(stabilization::decays().map(single)),
            Self::Horizon => cases.extend(stabilization::horizons().map(single)),
            Self::Consensus => cases.extend(stabilization::joint().map(read)),
            Self::Cost => cases.extend(stabilization::STAGES.map(|(label, stage)| Case {
                stage,
                ..single((label, stabilization::covered(1.)))
            })),
            Self::Taper => cases.extend(stabilization::TAILS.map(|(label, estimate)| Case {
                estimate,
                ..read((label, Reading::Joint(stabilization::Consensus::CENTER)))
            })),
            Self::Rebase | Self::Rollout | Self::Follow | Self::Read | Self::Leaf => {
                return Vec::new();
            }
        }
        cases
    }
}

pub(crate) fn guard(panel: Panel, study: GuardStudy) -> Result<()> {
    let Panel {
        train,
        start,
        budget,
        trials,
        ..
    } = panel;
    let fitted = panel.fit()?;
    let law = &fitted.law;
    let cubic = fitted.cubic(Start::Recovery);
    let extra = ordered(law, cubic.motion);
    let report = |name: &str, data| panel.report("guard", name, data);
    report("Direct", direct(law, Start::Recovery, start, trials)?);
    let cases = match study {
        GuardStudy::Rebase => return fortify::study(law, cubic, budget, start, trials, report),
        GuardStudy::Rollout => return follow::complete(law, cubic, budget, start, trials, report),
        GuardStudy::Follow => return follow::study(law, cubic, budget, start, trials, report),
        GuardStudy::Read => {
            return stabilization::readouts(law, cubic, budget, start, trials, report);
        }
        GuardStudy::Leaf => return stabilization::study(law, cubic, budget, start, trials, report),
        other => other.cases(),
    };
    let reference = Use::Both.evaluate(law, cubic, budget, start, trials)?;
    report("Search", reference);
    for Case {
        depth,
        limit,
        trigger,
        mode,
        label,
        reader,
        stage,
        estimate,
    } in cases
    {
        let guard = check(depth, limit)?;
        let (
            mut decisions,
            mut disagree,
            mut changes,
            mut calls,
            mut reused,
            mut forced,
            mut exhausted,
        ) = (0_u64, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64);
        let reset = std::cell::Cell::new(false);
        let mut tail = Remainder::default();
        let guided = Use::Both.guide_stage(law, cubic, |c| estimate.value(c), stage)?;
        let mut planner = Planner::new(guided, budget);
        planner.spec.noise = Noise::Zero;
        let review = |obs: &View,
                      tree: &arbolearn::model::ModelSearch<State, usize, f64>,
                      decision: &Decision<usize, _>| {
            let pick = decision.action;
            if limit == 0 {
                return Ok(pick);
            }
            let suggested = push(law, obs.state);
            decisions += 1;
            disagree += u64::from(pick != suggested);
            if reset.replace(false) {
                tail.clear();
            }
            let used = tail.check(mode, obs, extra)?;
            calls += u64::from(used);
            if let Some(action) = tail.committed(mode) {
                changes += u64::from(pick != action);
                return Ok(action);
            }
            if tail.is_empty()
                && !trigger.active(
                    pick != suggested,
                    || tree.outcome().has_terminal(),
                    || law.value().cost(obs.state.map(f64::from)),
                )
            {
                return Ok(pick);
            }
            let available = guard.budget.checked_sub(used).ok_or(PlanError::Model)?;
            let query = SurvivalGuard {
                budget: available,
                ..guard
            };
            let (checked, path) = query.compare_all(tree, pick, extra).map_err(|err| {
                eprintln!("verification failed for {pick} at {:?} ({err})", obs.state);
                PlanError::Model
            })?;
            let action = tail.choose(mode, &checked, path);
            changes += u64::from(pick != action);
            calls += u64::from(checked.calls);
            reused += checked.reused;
            forced += u64::from(matches!(checked.recommended, Survival::Forced(_)));
            exhausted += u64::from(
                checked.calls == available
                    && (checked.recommended == Survival::Unknown
                        || (matches!(checked.recommended, Survival::Forced(_))
                            && checked.alternative == Survival::Unknown)),
            );
            Ok(action)
        };
        let reviewed = |mut policy| {
            cubic
                .start
                .score_with_reset(&mut policy, start, trials, || reset.set(true))
        };
        if reader.is_some() {
            planner.play = arbolearn::rl::planning::Play::Mode;
        }
        let measured = match reader {
            Some(Reading::Joint(rule)) => {
                let mut policy = planner
                    .recurrent()
                    .with_tree_policy(rule.reader())
                    .with_review(review);
                cubic
                    .start
                    .score_with_reset(&mut policy, start, trials, || reset.set(true))?
            }
            Some(Reading::Single(rule)) => reviewed(
                planner
                    .recurrent()
                    .with_tree_policy(rule)
                    .with_review(review),
            )?,
            None => reviewed(planner.recurrent().with_review(review))?,
        };
        if limit == 0 {
            if reader.is_some() {
                report(label, measured);
            } else if measured != reference {
                return Err("unmodified readout disagrees with planner".into());
            }
            continue;
        }
        let scope = trigger.name();
        let separator = if label.is_empty() { "" } else { "-" };
        let name = format!("{label}{separator}{}{scope}{depth}x{limit}", mode.name());
        report(&name, measured);
        println!(
            "work {name} train {train} start {start} budget {budget} decisions {decisions} disagreed {disagree} forced {forced} changed {changes} calls {calls} reused {reused} exhausted {exhausted} kept {kept} invalidated {invalidated}",
            kept = tail.kept,
            invalidated = tail.invalidated
        );
    }
    Ok(())
}

#[test]
fn triggers_only_consult_the_evidence_they_need() {
    let no = || false;
    let zero = || 0.;
    let mut looked = false;
    assert!(Trigger::CostOrDisagree(16).active(true, no, || {
        looked = true;
        0.
    }));
    assert!(!looked);
    assert!(Trigger::Cost(16).active(false, no, || 16.));
    assert!(!Trigger::Cost(16).active(true, || true, || 15.99));
    assert!(!Trigger::Either.active(false, no, || 64.));
    assert!(Trigger::Either.active(false, || true, zero));
}
