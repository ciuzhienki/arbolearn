//! Back up unit reward alongside the real rewards on a fresh, bounded
//! model tree. Both teachers have zero leaf values and no transpositions.

use super::{Result, Value, json};
use arbolearn::{model::ModelOutcome, root::Branch, utility::Backup};

/// Reconstruct the measured Q, isolate discounted duration, and change
/// rewards or live leaf predictions without changing a single visit.
/// For the last column add back the initial potential at the root.
pub(super) fn replay(
    tree: &ModelOutcome<'_, usize, f64>,
    depth: u32,
    potential: impl Fn(u32) -> f64,
) -> Result<Vec<Branch<usize, [f64; 5]>>> {
    tree.try_replay_backups(&depth, |remaining, edge| {
        let next = remaining
            .checked_sub(1)
            .ok_or("transition beyond the horizon")?;
        let raw = edge.backup().ok_or("missing model backup")?;
        let reward = |reward| Backup { reward, ..raw };
        let centered = raw.shaped(potential(*remaining), potential(next));
        Ok((
            next,
            [
                raw,
                reward(0.),
                reward(1.),
                reward(raw.reward + 1.),
                centered,
            ],
        ))
    })
}

#[derive(Default)]
pub(super) struct Evidence {
    equal: usize,
    chosen_visits: u64,
    chosen_steps: f64,
    other_steps: f64,
    chosen_q: f64,
    other_q: f64,
    residual: f64,
    length_residual: f64,
    shift_residual: f64,
    shorter: usize,
    lower: usize,
}

impl Evidence {
    pub(super) fn observe(
        &mut self,
        tree: ModelOutcome<'_, usize, f64>,
        depth: u32,
    ) -> Result<usize> {
        let selected = tree.played_action().ok_or("no teacher recommendation")?;
        let root = tree.root_node();
        // Keep all evidence and estimates fixed. The zero-reward column
        // contains any leaf contribution, which cancels in the difference.
        let replay = replay(&tree, depth, |_| 0.)?;
        if replay.len() != root.edge_count() {
            return Err("missing teacher coverage".into());
        }
        let mut chosen = None;
        let mut others = 0usize;
        let (mut other_steps, mut other_q) = (0., 0.);
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for row in replay {
            let edge = root.edge(row.action).ok_or("missing edge")?;
            let q = edge.value().ok_or("missing teacher estimate")?;
            let [original, base, unit, shifted, _] = row.value;
            let steps = unit - base;
            self.residual = self.residual.max((q - original).abs());
            self.shift_residual = self.shift_residual.max((shifted - original - steps).abs());
            self.length_residual = self.length_residual.max((q - steps).abs());
            low = low.min(q);
            high = high.max(q);
            if edge.action == selected {
                self.chosen_visits += edge.visits;
                chosen = Some((steps, q));
            } else {
                other_steps += steps;
                other_q += q;
                others += 1;
            }
        }
        let (length, q) = chosen.ok_or("missing selected action")?;
        if others == 0 {
            return Err("no alternative".into());
        }
        let rest = other_steps / others as f64;
        self.chosen_steps += length;
        self.other_steps += rest;
        self.chosen_q += q;
        self.other_q += other_q / others as f64;
        self.shorter += usize::from(length < rest);
        self.lower += usize::from(q < high);
        self.equal += usize::from(low == high);
        Ok(selected)
    }

    pub(super) fn report(self, n: usize) -> Value {
        let count = n as f64;
        json!({
            "equal_q":self.equal, "lower_q":self.lower, "shorter":self.shorter,
            "visits":self.chosen_visits,
            "length":[self.chosen_steps/count,self.other_steps/count],
            "q":[self.chosen_q/count,self.other_q/count],
            "reward_residual":self.residual,"unit_residual":self.length_residual,
            "shift_residual":self.shift_residual,
        })
    }
}
