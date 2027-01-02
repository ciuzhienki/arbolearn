//! A guard proposes an action and a line that survives longer than
//! the rejected move. Compare three ways to handle the remaining line.
//! The environment can disagree with the fitted transition.
use super::*;
use std::collections::VecDeque;

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Carry {
    Discard,
    Commit,
    Check,
    Renew,
}

impl Carry {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Discard => "",
            Self::Commit => "commit-",
            Self::Check => "check-",
            Self::Renew => "renew-",
        }
    }
}

#[derive(Default)]
pub(super) struct Remainder {
    actions: VecDeque<usize>,
    pub(super) kept: u64,
    pub(super) invalidated: u64,
}

impl Remainder {
    pub(super) fn clear(&mut self) {
        self.actions.clear();
    }

    pub(super) fn is_empty(&self) -> bool {
        self.actions.is_empty()
    }

    // The previous witness is at most horizon - 1 steps long. The
    // plan experiment reserves these calls from the same 256-call cap.
    pub(super) fn check(
        &mut self,
        mode: Carry,
        obs: &View,
        step: impl Fn(&State, usize) -> std::result::Result<Step<View>, &'static str>,
    ) -> std::result::Result<u32, PlanError> {
        if self.is_empty() || mode == Carry::Commit {
            return Ok(0);
        }
        let mut current = obs.clone();
        let mut calls = 0;
        for &a in &self.actions {
            if !current.actions.contains(&a) {
                self.invalidated += 1;
                self.clear();
                break;
            }
            let edge = step(&current.state, a).map_err(|_| PlanError::Model)?;
            calls += 1;
            if edge.end.done() {
                self.invalidated += 1;
                self.clear();
                break;
            }
            current = edge.observation;
        }
        Ok(calls)
    }

    fn take(&mut self) -> Option<usize> {
        let action = self.actions.pop_front()?;
        self.kept += 1;
        Some(action)
    }

    pub(super) fn committed(&mut self, mode: Carry) -> Option<usize> {
        if matches!(mode, Carry::Commit | Carry::Check) {
            return self.take();
        }
        None
    }

    pub(super) fn choose(
        &mut self,
        mode: Carry,
        proof: &SurvivalCheck<usize>,
        path: Vec<usize>,
    ) -> usize {
        if mode == Carry::Discard {
            return proof.action;
        }
        // Retain a rechecked line until a fresh search certifies at
        // least as many steps. An open recommendation survived all 12.
        if mode == Carry::Renew
            && proof.recommended != Survival::Open
            && self.actions.len() > path.len()
            && let Some(next) = self.take()
        {
            return next;
        }
        self.actions = path.into();
        self.actions.pop_front().unwrap_or(proof.action)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn witness(recommended: Survival) -> SurvivalCheck<usize> {
        SurvivalCheck {
            action: 1,
            recommended,
            alternative: Survival::Open,
            calls: 0,
            reused: 0,
        }
    }

    #[test]
    fn continuation_invalidates_the_whole_line_on_a_mask_or_truncation() -> Result<()> {
        let view = View::new([0.; 4], [0, 1]);
        let mut tail = Remainder::default();
        for truncate in [true, false] {
            let action = tail.choose(Carry::Check, &witness(Survival::Forced(2)), vec![1, 0, 1]);
            assert_eq!(action, 1);
            let calls = tail.check(Carry::Check, &view, |_, action| {
                assert_eq!(action, 0);
                let mut edge = Step::new(View::new([0.; 4], [0]), 1.);
                if truncate {
                    edge.end = arbolearn::rl::End::Truncated;
                }
                Ok(edge)
            })?;
            assert_eq!(calls, 1);
            assert_eq!(tail.committed(Carry::Check), None);
        }
        assert_eq!((tail.invalidated, tail.kept), (2, 0));
        Ok(())
    }

    #[test]
    fn continuation_renews_only_a_longer_checked_witness() -> Result<()> {
        let view = View::new([0.; 4], [0, 1]);
        let mode = Carry::Renew;
        let mut tail = Remainder::default();
        let proof = witness(Survival::Unknown);
        assert_eq!(tail.choose(mode, &proof, vec![1, 0, 0, 0]), 1);
        let step = |_: &State, _: usize| Ok(Step::new(view.clone(), 1.));
        assert_eq!(tail.check(mode, &view, step)?, 3);
        assert_eq!(tail.committed(mode), None);
        assert_eq!(tail.choose(mode, &proof, vec![1, 1]), 0);
        assert_eq!(tail.kept, 1);
        assert_eq!(tail.check(mode, &view, step)?, 2);
        assert_eq!(tail.choose(mode, &proof, vec![1, 0]), 1);
        assert_eq!(tail.check(mode, &view, step)?, 1);
        assert_eq!(tail.choose(mode, &witness(Survival::Open), vec![]), 1);
        assert!(tail.is_empty());
        assert_eq!(tail.kept, 1);
        Ok(())
    }
}
