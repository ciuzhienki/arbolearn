//! Fit a single proposal to an equally weighted mixture of root policies.

use super::{CrossEntropy, Error};
use crate::rl::{Transition, training::Learner};
use crate::root::{TrainingTargets, with_policy};

impl CrossEntropy {
    fn teacher_mass<A: AsRef<[f64]>, U>(
        &self,
        teacher: &TrainingTargets<A, U>,
    ) -> Result<f64, Error> {
        for (label, _) in &teacher.policy {
            self.check_candidate(label.as_ref())?;
        }
        teacher.policy_mass().map_err(|_| Error::InvalidPolicy)
    }

    pub(super) fn fit_policies<'a, A: AsRef<[f64]> + 'a, U: 'a>(
        &mut self,
        rows: impl ExactSizeIterator<Item = &'a TrainingTargets<A, U>> + Clone,
    ) -> Result<(), Error> {
        let n = rows.len();
        with_policy(n, |masses| {
            for (target, mass) in rows.clone().zip(&mut *masses) {
                *mass = self.teacher_mass(target)?;
            }
            // A single root and a batch with equal masses share one
            // divisor. Keep their original weights through cancellation,
            // exactly as TrainingTargets::action_moments does.
            let &first = masses.first().ok_or(Error::InvalidPolicy)?;
            if masses.iter().all(|&mass| mass == first) {
                return self.fit_samples(
                    rows.flat_map(TrainingTargets::weighted_actions),
                    first * n as f64,
                );
            }
            // Normalize distinct masses so every teacher has one vote.
            let selected = rows.zip(masses.iter()).flat_map(|(target, &mass)| {
                target.weighted_actions().map(move |(p, x)| (p / mass, x))
            });
            // Pool the proposals before measuring spread, so differences
            // between roots contribute even for deterministic teachers.
            self.fit_samples(selected, n as f64)
        })
    }
}

/// Fit pooled population moments, with one vote per root. The batch must be
/// nonempty. Every row must satisfy [`CrossEntropy::distill`]. A rejected
/// row leaves the entire distribution unchanged. This never draws samples.
impl<A: AsRef<[f64]>, U> Learner<TrainingTargets<A, U>> for CrossEntropy {
    type Report = ();
    type Error = Error;

    fn update(&mut self, batch: &[&TrainingTargets<A, U>]) -> Result<(), Error> {
        self.fit_policies(batch.iter().copied())
    }
}

/// Read the teacher from [`Transition::info`]. The executed action, reward
/// and observation do not condition this global proposal. Use a separate
/// optimizer for each group of states that should have its own proposal.
impl<O, X, R, A: AsRef<[f64]>, U> Learner<Transition<O, X, R, TrainingTargets<A, U>>>
    for CrossEntropy
{
    type Report = ();
    type Error = Error;

    fn update(
        &mut self,
        batch: &[&Transition<O, X, R, TrainingTargets<A, U>>],
    ) -> Result<(), Error> {
        self.fit_policies(batch.iter().map(|row| &row.info))
    }
}
