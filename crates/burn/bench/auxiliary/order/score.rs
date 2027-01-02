//! Revalue the leaves of each completed search without another transition.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Top {
    pub first: usize,
    last: usize,
}

impl Top {
    pub fn new(q: &[f64]) -> Result<Self> {
        let (first, best) = masked_argmax(q, None, None)?;
        let last = q.iter().rposition(|&v| v == best).ok_or("empty scores")?;
        Ok(Self { first, last })
    }

    pub fn tied(self) -> bool {
        self.first != self.last
    }
}

#[derive(Default)]
pub(super) struct Audit {
    pub roots: usize,
    pub residual: f64,
    raw_tie: usize,
    shift_tie: usize,
    changes: [usize; 4],
    overrides: usize,
    tied_overrides: usize,
    shift_changes: usize,
    tied_changes: usize,
    no_penalty: usize,
    no_penalty_ties: usize,
}

impl Audit {
    pub fn read(
        &mut self,
        arm: Arm,
        state: &State,
        tree: ModelOutcome<'_, usize, f64>,
        tail: Tail,
        budget: u32,
    ) -> Result<usize> {
        let initial = state.remaining;
        let m = tail.at(1);
        let mut nodes = tree.try_replay_backups(&initial, |h, edge| {
            let next = h.checked_sub(1).ok_or("past horizon")?;
            let step = edge.backup().ok_or("missing edge")?;
            let shaped = step.shaped(tail.at(*h), tail.at(next));
            // Subtract m at each real step. A genuine early terminal
            // also loses every future m from the common baseline.
            let missing = if step.discount == 0. {
                GAMMA * tail.at(next)
            } else {
                0.
            };
            let centered = Backup {
                reward: step.reward - m - missing,
                ..step
            };
            Ok::<_, Box<dyn std::error::Error>>((next, [step, shaped, centered]))
        })?;
        nodes.sort_unstable_by_key(|r| r.action);
        let root = tree.root_node();
        if nodes.len() != root.edge_count()
            || nodes.iter().map(|r| r.visits).sum::<u64>() != u64::from(budget)
        {
            return Err("incomplete coverage".into());
        }
        let mut raw = Vec::with_capacity(nodes.len());
        let mut shift = Vec::with_capacity(nodes.len());
        let mut unpenalized = true;
        for (action, r) in nodes.into_iter().enumerate() {
            if action != r.action {
                return Err("action mapping".into());
            }
            let q = root
                .edge(action)
                .and_then(|edge| edge.value())
                .ok_or("missing Q")?;
            let [base, shaped, centered] = r.value;
            self.residual = self
                .residual
                .max((q - base).abs())
                .max((centered - shaped).abs());
            raw.push(q);
            shift.push(shaped + tail.at(initial));
            unpenalized &= centered == 0.;
        }
        let proposed = tree.played_action().ok_or("missing recommendation")?;
        self.choose(arm, &raw, &shift, proposed, unpenalized, state.ticket)
    }

    fn choose(
        &mut self,
        arm: Arm,
        raw: &[f64],
        shift: &[f64],
        proposed: usize,
        unpenalized: bool,
        ticket: u64,
    ) -> Result<usize> {
        let before = Top::new(raw)?;
        let after = Top::new(shift)?;
        self.roots += 1;
        self.raw_tie += usize::from(before.tied());
        self.shift_tie += usize::from(after.tied());
        self.no_penalty += usize::from(unpenalized);
        self.no_penalty_ties += usize::from(unpenalized && after.tied());
        if before.first != after.first {
            let category = 2 * usize::from(before.tied()) + usize::from(after.tied());
            *self.changes.get_mut(category).ok_or("category")? += 1;
        }
        self.shift_changes += usize::from(proposed != after.first);
        self.tied_changes += usize::from(proposed != after.first && after.tied());
        let sample = |q: &[f64]| {
            Rule::GREEDY
                .sample_scores(q, &mut Rng::new(ticket))
                .map(|x| x.0)
        };
        let play = match arm {
            Arm::Base | Arm::Root | Arm::Inside | Arm::Both | Arm::Shuffle => proposed,
            Arm::First => before.first,
            Arm::Last => before.last,
            Arm::Random => sample(raw)?,
            Arm::ShiftFirst => after.first,
            Arm::ShiftLast => after.last,
            Arm::ShiftRandom | Arm::ShuffleShift => sample(shift)?,
            Arm::ShiftKeep => {
                let [winner] =
                    preferred_maxima(proposed, shift.iter().enumerate().map(|(a, &q)| (a, [q])))?;
                winner
            }
        };
        self.overrides += usize::from(play != proposed);
        self.tied_overrides += usize::from(play != proposed && after.tied());
        Ok(play)
    }

    pub fn report(&self) -> Value {
        json!({"raw_tie":self.raw_tie,"shift_tie":self.shift_tie,"changes":self.changes,
            "overrides":self.overrides,"tied_overrides":self.tied_overrides,"shift_changes":self.shift_changes,
            "tied_changes":self.tied_changes,"no_penalty":self.no_penalty,"no_penalty_ties":self.no_penalty_ties,
            "residual":self.residual})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tied_maximum_can_exclude_the_recommendation() -> Result<()> {
        let mut audit = Audit::default();
        let raw = [3., 2., 1.];
        let shift = [1., 3., 3.];
        for (rule, proposed, winner) in [
            (Arm::ShiftKeep, 0, 1),
            (Arm::ShiftKeep, 2, 2),
            (Arm::ShiftFirst, 2, 1),
            (Arm::ShiftLast, 1, 2),
        ] {
            assert_eq!(
                audit.choose(rule, &raw, &shift, proposed, false, 1)?,
                winner
            );
        }
        assert_eq!(audit.changes, [0, 4, 0, 0]);
        assert_eq!(audit.shift_tie, 4);
        assert_eq!(audit.tied_overrides, 3);
        Ok(())
    }

    #[test]
    fn a_small_strict_gap_never_counts_as_a_tie() -> Result<()> {
        let mut audit = Audit::default();
        let close = [1., 1. + f64::EPSILON];
        for rule in [
            Arm::First,
            Arm::Random,
            Arm::ShiftKeep,
            Arm::ShiftFirst,
            Arm::ShiftRandom,
        ] {
            assert_eq!(audit.choose(rule, &close, &close, 0, false, 5)?, 1);
        }
        assert_eq!(audit.raw_tie, 0);
        assert_eq!(audit.tied_overrides, 0);
        Ok(())
    }
}
