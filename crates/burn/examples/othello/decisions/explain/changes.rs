//! Compare chosen and optimal actions on the same root, from the mover's
//! perspective. The old and new trees can have different visit schedules.

use arbolearn::root::{DecisionAudit, DecisionGrade as Grade};
use std::cmp::Ordering;

#[derive(Default, Debug, PartialEq)]
struct Misses {
    unseen: usize,
    below: usize,
    equal: usize,
    above: usize,
    possible: usize,
    certain: usize,
    first: usize,
}

impl Misses {
    fn add(&mut self, audit: DecisionAudit) {
        match audit.grade {
            Grade::Hit => return,
            Grade::Unseen => self.unseen += 1,
            Grade::Seen(Ordering::Less) => self.below += 1,
            Grade::Seen(Ordering::Equal) => self.equal += 1,
            Grade::Seen(Ordering::Greater) => self.above += 1,
        }
        self.possible += usize::from(audit.can_hit());
        self.certain += usize::from(audit.must_hit());
        self.first += usize::from(audit.first_is_optimal);
    }

    fn report(&self, name: &str) {
        let Self {
            unseen,
            below,
            equal,
            above,
            ..
        } = self;
        print!(
            " {name}_unseen={unseen} {name}_below={below} {name}_equal={equal} {name}_above={above}"
        );
    }

    fn counterfactual(&self, name: &str) {
        print!(
            " {name}_possible={} {name}_certain={} {name}_first={}",
            self.possible, self.certain, self.first
        );
    }
}

#[derive(Default)]
pub(super) struct Changes {
    missed: Misses,
    dropped: Misses,
    recovered: Misses,
    lose_possible: usize,
    lose_certain: usize,
    lose_first: usize,
    expected_hits: f64,
}

impl Changes {
    pub(super) fn observe(&mut self, previous: &mut Option<DecisionAudit>, now: DecisionAudit) {
        self.missed.add(now);
        self.expected_hits += now.greedy_probability();
        if now.grade == Grade::Hit {
            self.lose_possible += usize::from(!now.must_hit());
            self.lose_certain += usize::from(!now.can_hit());
            self.lose_first += usize::from(!now.first_is_optimal);
        }
        // Attribute each reversal to the tree that made the mistake.
        if let Some(old) = previous.replace(now) {
            if old.grade == Grade::Hit {
                self.dropped.add(now);
            } else if now.grade == Grade::Hit {
                self.recovered.add(old);
            }
        }
    }

    pub(super) fn report(&self, budget: u32) {
        print!("switches budget={budget}");
        self.missed.report("missed");
        self.dropped.report("dropped");
        self.recovered.report("recovered");
        self.missed.counterfactual("missed");
        self.dropped.counterfactual("dropped");
        self.recovered.counterfactual("recovered");
        println!(
            " lose_possible={} lose_certain={} lose_first={} expected_hits={:.6}",
            self.lose_possible, self.lose_certain, self.lose_first, self.expected_hits
        );
    }
}

#[test]
fn reversals_use_the_losing_tree_and_account_for_all_tied_actions() -> super::Result<()> {
    use arbolearn::root::Branch;
    let row = |values: &[f64], best| {
        let branches = values.iter().enumerate().map(|(a, &q)| Branch::new(a, q));
        DecisionAudit::from_branches(0, &0, branches, |a| Some(*a == best))
    };
    let mut stats = Changes::default();
    let mut last = None;
    for audit in [
        row(&[-1.], 1)?,
        row(&[1., 0.], 0)?,
        row(&[0., 1.], 0)?,
        row(&[0., -0.], 1)?,
        row(&[0.5, 0.], 1)?,
        row(&[0., 0.], 0)?,
        row(&[-0.5, 0., 0.5], 1)?,
        row(&[-0.5, 0.], 1)?,
    ] {
        stats.observe(&mut last, audit);
    }
    assert_eq!(
        stats.missed,
        Misses {
            unseen: 1,
            below: 1,
            equal: 1,
            above: 2,
            possible: 2,
            certain: 1,
            first: 1,
        }
    );
    assert_eq!(
        stats.recovered,
        Misses {
            unseen: 1,
            below: 1,
            ..Misses::default()
        }
    );
    assert_eq!(
        stats.dropped,
        Misses {
            equal: 1,
            above: 1,
            possible: 1,
            ..Misses::default()
        }
    );
    assert_eq!(stats.lose_possible, 2);
    assert_eq!(stats.lose_certain, 1);
    assert_eq!(stats.lose_first, 1);
    assert_eq!(stats.expected_hits, 3.);
    Ok(())
}
