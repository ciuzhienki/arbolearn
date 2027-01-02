//! Compare two root actions with the same feedback policy after the first
//! push. Losing under this policy is weaker evidence than forced failure.

use super::*;
use arbolearn::search::NodeView;

// The controller only sees the physical coordinates. Match its
// lookahead to the real episode even when many low-risk states skip
// review. Signal a fresh episode through score_with_reset.
pub(super) struct Deadline(std::cell::Cell<usize>);

impl Deadline {
    pub(super) fn new() -> Self {
        Self(std::cell::Cell::new(CartPole::LIMIT))
    }

    pub(super) fn reset(&self) {
        self.0.set(CartPole::LIMIT);
    }

    pub(super) fn first(&self) -> bool {
        self.0.get() == CartPole::LIMIT
    }

    pub(super) fn take(&self, limit: u32) -> std::result::Result<NonZeroU32, PlanError> {
        let remaining = self.0.get();
        let horizon =
            NonZeroU32::new(remaining.min(limit as usize) as u32).ok_or(PlanError::Model)?;
        self.0.set(remaining - 1);
        Ok(horizon)
    }
}

#[test]
fn a_review_never_probes_past_the_episode() -> Result<()> {
    let clock = Deadline::new();
    for n in (1..=CartPole::LIMIT).rev() {
        assert_eq!(clock.first(), n == CartPole::LIMIT);
        assert_eq!(clock.take(48)?.get() as usize, n.min(48));
    }
    assert!(clock.take(12).is_err());
    clock.reset();
    assert!(clock.first());
    assert_eq!(clock.take(48)?.get(), 48);
    Ok(())
}

#[derive(Default)]
struct Work {
    decisions: u64,
    changed: u64,
    lost: u64,
    calls: u64,
    reused: u64,
}

// A cursor is tied to one tree and a single path. After the first
// missing edge it stays outside the tree, even if actions repeat.
pub(super) fn cursor(
    tree: &arbolearn::model::ModelSearch<State, usize, f64>,
) -> impl FnMut(usize) -> std::result::Result<Option<State>, PlanError> + '_ {
    let mut node = Some(tree.outcome().root_node());
    move |action| {
        node = cached(node, action);
        node.map(|child| tree.node_handle(child).copied().ok_or(PlanError::Model))
            .transpose()
    }
}

impl Work {
    fn follow(
        &mut self,
        initial: State,
        motion: Motion<'_>,
        law: &Law,
        tree: &arbolearn::model::ModelSearch<State, usize, f64>,
        mut action: usize,
        limit: u32,
    ) -> std::result::Result<Option<u32>, PlanError> {
        let mut state = initial;
        let mut known = cursor(tree);
        for step in 1..=limit {
            state = if let Some(child) = known(action)? {
                self.reused += 1;
                child
            } else {
                self.calls += 1;
                let edge = motion.step(&state, action).map_err(|_| PlanError::Model)?;
                match edge.end {
                    End::Terminated => return Ok(Some(step)),
                    End::Truncated => return Err(PlanError::Model),
                    End::Continuing => edge.observation.state,
                }
            };
            if step < limit {
                action = push(law, state);
            }
        }
        Ok(None)
    }

    // Test only through the proposed action's first failure. An
    // alternative still active on that step has a strictly longer run.
    fn review(
        &mut self,
        limit: u32,
        pick: usize,
        mut next: impl FnMut(usize, u32, &mut Work) -> std::result::Result<Option<u32>, PlanError>,
    ) -> std::result::Result<usize, PlanError> {
        let Some(depth) = next(pick, limit, self)? else {
            return Ok(pick);
        };
        self.lost += 1;
        let alternative = 1 - pick;
        if next(alternative, depth, self)?.is_none() {
            self.changed += 1;
            return Ok(alternative);
        }
        Ok(pick)
    }
}

// In this experiment every live state offers both pushes. The simulator
// has no time limit and all rewards are one. Examine a completed decision
// edge once, without changing visits or the search target.
fn cached(
    node: Option<NodeView<'_, usize, f64>>,
    action: usize,
) -> Option<NodeView<'_, usize, f64>> {
    node?
        .edge(action)?
        .child
        .filter(|child| child.kind() == NodeKind::Decision(0))
}

pub(super) fn study(
    law: &Law,
    cubic: Controller<'_>,
    budget: u32,
    start: u64,
    trials: usize,
    report: impl Fn(&str, Metrics),
) -> Result<()> {
    report(
        "Search",
        Use::Both.evaluate(law, cubic, budget, start, trials)?,
    );
    for depth in [4, 8, 12, 24, 48, 96] {
        let mut stats = Work::default();
        let clock = Deadline::new();
        let mut planner = Planner::new(Use::Both.guide(law, cubic)?, budget);
        planner.spec.noise = Noise::Zero;
        let mut policy = planner
            .recurrent()
            .with_review(|obs: &View, tree, decision| {
                let horizon = clock.take(depth)?;
                stats.decisions += 1;
                let pick = decision.action;
                if law.value().cost(obs.state.map(f64::from)) < 16. {
                    return Ok(pick);
                }
                stats.review(horizon.get(), pick, |action, limit, work| {
                    work.follow(obs.state, cubic.motion, law, tree, action, limit)
                })
            });
        let measured = cubic
            .start
            .score_with_reset(&mut policy, start, trials, || clock.reset())?;
        let name = format!("Feedback{depth}");
        report(&name, measured);
        let Work {
            decisions,
            lost,
            changed,
            calls,
            reused,
        } = stats;
        println!(
            "follow {name} start {start} budget {budget} decisions {decisions} lost {lost} changed {changed} calls {calls} reused {reused}"
        );
    }
    Ok(())
}

#[test]
fn follow_shortens_the_second_run_and_preserves_ties() -> Result<()> {
    let mut work = Work::default();
    for (lifetime, choice) in [(Some(2), 1), (Some(3), 1), (None, 0)] {
        assert_eq!(
            work.review(12, 1, |action, depth, _| {
                if action == 1 {
                    assert_eq!(depth, 12);
                    Ok(Some(3))
                } else {
                    assert_eq!(depth, 3);
                    Ok(lifetime)
                }
            })?,
            choice
        );
    }
    assert_eq!(
        work.review(12, 1, |a, _, _| {
            assert_eq!(a, 1);
            Ok(None)
        })?,
        1
    );
    assert_eq!((work.lost, work.changed), (3, 1));
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
enum Review {
    Play(usize),
    Check(u32),
}

// A short-lived improvement over one bad line need not survive the
// next replanning step. Only override on a complete feedback rollout.
// If both rollouts fail, spend the remainder on a forced-failure check.
impl Work {
    fn complete(
        &mut self,
        limit: u32,
        pick: usize,
        mut next: impl FnMut(usize, &mut Work) -> std::result::Result<Option<u32>, PlanError>,
    ) -> std::result::Result<Review, PlanError> {
        let before = self.calls;
        if next(pick, self)?.is_none() {
            return Ok(Review::Play(pick));
        }
        self.lost += 1;
        let other = 1 - pick;
        if next(other, self)?.is_none() {
            self.changed += 1;
            return Ok(Review::Play(other));
        }
        let used = u32::try_from(self.calls - before).map_err(|_| PlanError::Model)?;
        Ok(Review::Check(
            limit.checked_sub(used).ok_or(PlanError::Model)?,
        ))
    }
}

pub(super) fn complete(
    law: &Law,
    cubic: Controller<'_>,
    budget: u32,
    start: u64,
    trials: usize,
    report: impl Fn(&str, Metrics),
) -> Result<()> {
    const CAP: u32 = 256;
    let extra = ordered(law, cubic.motion);
    let horizon = NonZeroU32::new(12).ok_or("empty horizon")?;
    for (label, weight) in [
        ("FiveEighths", 0.625),
        ("SevenEighths", 0.875),
        ("Full", 1.),
    ] {
        for depth in [24, 48, 96] {
            let mut work = Work::default();
            let clock = Deadline::new();
            let mut checks = 0_u64;
            let mut vetoes = 0_u64;
            let mut planner = Planner::new(Use::Both.guide(law, cubic)?, budget);
            planner.spec.noise = Noise::Zero;
            planner.play = arbolearn::rl::planning::Play::Mode;
            let mut policy = planner
                .recurrent()
                .with_tree_policy(stabilization::covered(weight))
                .with_review(|obs: &View, tree, decision| {
                    let steps = clock.take(depth)?;
                    let pick = decision.action;
                    work.decisions += 1;
                    if law.value().cost(obs.state.map(f64::from)) < 16. {
                        return Ok(pick);
                    }
                    let left = match work.complete(CAP, pick, |action, stats| {
                        stats.follow(obs.state, cubic.motion, law, tree, action, steps.get())
                    })? {
                        Review::Play(action) => return Ok(action),
                        Review::Check(left) => left,
                    };
                    checks += 1;
                    let guard = SurvivalGuard {
                        horizon: horizon.min(steps),
                        budget: left,
                    };
                    let (proof, _) = guard
                        .compare_all(tree, pick, extra)
                        .map_err(|_| PlanError::Model)?;
                    work.calls += u64::from(proof.calls);
                    work.reused += proof.reused;
                    vetoes += u64::from(proof.action != pick);
                    Ok(proof.action)
                });
            let measured = cubic
                .start
                .score_with_reset(&mut policy, start, trials, || clock.reset())?;
            let name = format!("{label}{depth}");
            report(&name, measured);
            let Work {
                decisions,
                changed,
                lost,
                calls,
                reused,
            } = work;
            println!(
                "follow {name} start {start} budget {budget} decisions {decisions} lost {lost} changed {changed} calls {calls} reused {reused} checks {checks} vetoes {vetoes}"
            );
        }
    }
    Ok(())
}

#[test]
fn complete_requires_an_open_alternative_and_charges_both_failures() -> Result<()> {
    let mut work = Work::default();
    for (ends, expected) in [
        ([None, Some(1)], Review::Play(0)),
        ([Some(2), None], Review::Play(1)),
        ([Some(2), Some(7)], Review::Check(7)),
        ([Some(5), Some(1)], Review::Check(10)),
    ] {
        let choice = work.complete(16, 0, |a, stats| {
            let stop = ends[a];
            stats.calls += u64::from(stop.unwrap_or(8));
            Ok(stop)
        })?;
        assert_eq!(choice, expected);
    }
    assert_eq!((work.lost, work.changed, work.calls), (3, 1, 33));
    Ok(())
}
