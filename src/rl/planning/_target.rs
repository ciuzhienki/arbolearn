//! Choose an action from the final root labels or the search recommendation.
use super::{Decision, PlanError, Play, Rng, Target, TargetDecision, TrainingTargets, search};
use crate::root::{self, PolicyCost, Rule};

type Labels<A, U> = (TrainingTargets<A, U>, PolicyCost);

pub(super) fn targets<G: search::Environment>(
    out: &search::Outcome<'_, G>,
    target: Target,
) -> Result<Labels<G::Action, G::Utility>, PlanError> {
    let rule: root::BranchRule = match target {
        Target::Improved => return Ok((out.training_targets(), PolicyCost::default())),
        Target::Recommended => {
            return Ok((
                out.recommended_targets().ok_or(PlanError::NoAction)?,
                PolicyCost::default(),
            ));
        }
        Target::Weighted(rule) => rule.into(),
        Target::Prior(update) => update.into(),
    };
    out.targets_with_cost(rule).map_err(read_error)
}

pub(super) fn read_error(error: root::Error) -> PlanError {
    match error {
        root::Error::NoDecision | root::Error::NoVisits => PlanError::NoAction,
        root::Error::NonFinite => PlanError::Search(search::Error::NonFiniteValue),
        _ => PlanError::InvalidPolicy,
    }
}

impl Play {
    // A custom tree reader supplies its own labels and supersedes the planner's target.
    pub(super) fn choose_target<A: Copy, U>(
        self,
        target: Option<Target>,
        info: &TrainingTargets<A, U>,
        rng: &mut Rng,
        recommend: impl FnOnce() -> Option<A>,
    ) -> Result<A, root::Error> {
        let recommended = match (self, target) {
            // The one-hot label already records the search's tie breaking.
            (Self::Recommended, Some(Target::Recommended)) => {
                info.policy.iter().find_map(|&(a, p)| (p > 0.).then_some(a))
            }
            (Self::Recommended, _) => recommend(),
            (Self::Improved, Some(Target::Weighted(rule @ Rule::EpsilonGreedy(e)))) if e > 0. => {
                // Count eligible slots after masking, coverage, and pooling, including zero weights.
                rule.validate_sampling(info.policy.len())?;
                None
            }
            _ => None,
        };
        self.choose(recommended, info, rng)
            .ok_or(root::Error::NoDecision)
    }
}

pub(super) fn choose<G: search::Environment>(
    play: Play,
    out: &search::Outcome<'_, G>,
    target: Option<Target>,
    mut info: TrainingTargets<G::Action, G::Utility>,
    observed: &[G::Action],
    rng: &mut Rng,
) -> Result<TargetDecision<G::Action, G::Utility>, PlanError> {
    if play != Play::Recommended
        && (!matches!(out.root_node().kind(), search::NodeKind::Decision(_))
            || out.allowed_edges().next().is_none())
    {
        return Err(PlanError::NoAction);
    }
    if info.policy.len() != observed.len() {
        info.policy.retain(|(a, _)| observed.contains(a));
    }
    let action = play
        .choose_target(target, &info, rng, || out.played_action())
        .map_err(|error| match play {
            Play::Recommended => read_error(error),
            Play::Improved | Play::Mode => PlanError::InvalidPolicy,
        })?;
    Ok(Decision { action, info })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_separate_recommendation_reads_the_search_again() {
        let info = TrainingTargets {
            policy: vec![(2, 0.), (4, 1.)],
            value: Some(1.),
        };
        let mut rng = Rng::new(9);
        let mut expected = rng.clone();
        for play in [Play::Recommended, Play::Mode, Play::Improved] {
            for target in [
                Some(Target::Recommended),
                Some(Target::Improved),
                Some(Rule::Argmax.into()),
                None,
            ] {
                let needed = play == Play::Recommended && target != Some(Target::Recommended);
                let chosen = play.choose_target(target, &info, &mut rng, || {
                    assert!(needed);
                    Some(2)
                });
                let recommendation = if needed { Some(2) } else { Some(4) };
                assert_eq!(
                    chosen.ok(),
                    play.choose(recommendation, &info, &mut expected)
                );
                assert_eq!(rng, expected);
            }
        }
    }
}
