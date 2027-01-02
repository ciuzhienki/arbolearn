//! The population distribution can generate actions at any depth of a sampled tree.

use super::{CrossEntropy, Error};
use crate::rl::planning::{Proposal, proposals::Prediction};
use crate::rng::Rng;

/// A frozen diagonal Gaussian for a sampled tree, with a state-dependent leaf value. It uses each slot's search stream. No optimizer state is mutated during planning.
pub struct GaussianProposal<'a, const N: usize, V> {
    policy: &'a CrossEntropy,
    value: V,
}

impl CrossEntropy {
    /// Use this distribution to propose arrays of `N` real parameters. Supply a value function for any open successor. This gives a full sampled planner or a single sweep, including the cross-entropy elite rule. Read the root with [`SampledPlanner::search`](crate::rl::planning::SampledPlanner::search) and pass it to [`CrossEntropy::fit_outcome`] to keep the distribution when all returns are equal. A planner decision stores only the teaching probabilities, which [`CrossEntropy::distill`] always fits.
    ///
    /// # Errors
    ///
    /// The parameter width must be `N`.
    ///
    /// ```
    /// use arbolearn::rl::{Step,evolution::{CrossEntropy,CemConfig},planning::SampledPlanner};
    /// use arbolearn::{rng::Rng, root::Rule};
    /// let mut model=CrossEntropy::new([0.;2],1.,CemConfig {population:32,elite:8,floor:0.01},42)?;
    /// let reward = |_:&(),x:&[f64;2],_:&mut Rng| {
    ///     Ok::<_,()>(Step::terminal((), -(x[0]-1.).powi(2) - x[1].powi(2)))
    /// };
    /// let proposal=model.proposal::<2,_>(|_:&()|0.)?;
    /// let roots=SampledPlanner::sweep(reward,proposal,32).search(&[(2,&())])?;
    /// for root in &roots {
    ///     assert!(model.fit_outcome(root,Rule::Elite(8))?);
    /// }
    /// # Ok::<(),Box<dyn std::error::Error>>(())
    /// ```
    pub fn proposal<const N: usize, V>(
        &self,
        value: V,
    ) -> Result<GaussianProposal<'_, N, V>, Error> {
        if N != self.center.len() {
            return Err(Error::Width);
        }
        Ok(GaussianProposal {
            policy: self,
            value,
        })
    }
}

impl<const N: usize, S, V: Fn(&S) -> f64> Proposal<S> for GaussianProposal<'_, N, V> {
    type Action = [f64; N];
    type Candidate = [f64; N];
    type Parameters = ();
    type Error = Error;

    fn predict(&mut self, states: &[&S], out: &mut Vec<Prediction<()>>) -> Result<(), Error> {
        out.extend(states.iter().map(|s| Prediction {
            policy: (),
            value: (self.value)(s),
        }));
        Ok(())
    }

    fn predict_root(&mut self, states: &[&S], out: &mut Vec<Prediction<()>>) -> Result<(), Error> {
        out.resize(
            states.len(),
            Prediction {
                policy: (),
                value: 0.,
            },
        );
        Ok(())
    }

    fn draw(&self, _: &S, _: &(), _: usize, rng: &mut Rng) -> Result<[f64; N], Error> {
        self.policy.sample(rng)
    }
    fn action(&self, candidate: [f64; N]) -> [f64; N] {
        candidate
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::{Policy, Step, evolution::CemConfig, planning::SampledPlanner};
    use crate::root::Rule;

    #[test]
    fn both_sweeps_and_deeper_trees_feed_the_same_gaussian() {
        let config = CemConfig {
            population: 64,
            elite: 8,
            floor: 0.05,
        };
        let mut model = CrossEntropy::new([0.; 2], 1., config, 17).unwrap();
        let stream = model.state().stream;
        let mut rng = Rng::new(1);
        let loss = |x: &[f64]| (x[0] - 1.).powi(2) + (x[1] + 2.).powi(2);
        let reward = |depth: &usize, x: &[f64; 2], _: &mut Rng| {
            Ok::<_, ()>(if *depth == 0 {
                Step::new(1, -loss(x))
            } else {
                Step::terminal(2, -loss(x))
            })
        };
        assert!(matches!(
            model.proposal::<1, _>(|_: &usize| 0.),
            Err(Error::Width)
        ));
        for _ in 0..12 {
            let proposal = model
                .proposal::<2, _>(|s: &usize| {
                    assert_eq!(*s, 1);
                    0.
                })
                .unwrap();
            let mut planner = SampledPlanner::sweep(reward, proposal, 64).with_rule(Rule::Elite(8));
            let sample = planner.act(&0, &mut rng).unwrap();
            model.distill(&sample.info).unwrap();
        }
        assert!(loss(model.center()) < 0.01);
        let proposal = model.proposal::<2, _>(|_: &usize| 0.).unwrap();
        let mut planner = SampledPlanner::new(reward, proposal, 64).with_rule(Rule::Boltzmann(0.1));
        let sample = planner.act(&0, &mut rng).unwrap();
        assert!(sample.info.policy.len() < 64);
        model.distill(&sample.info).unwrap();
        assert!(loss(model.center()) < 0.05);
        let proposal = model.proposal::<2, _>(|_: &usize| 0.).unwrap();
        let roots = SampledPlanner::new(reward, proposal, 64)
            .search(&[(3, &0)])
            .unwrap();
        let rule = Rule::Boltzmann(0.1);
        for root in &roots {
            assert_eq!(root.policy.iter().map(|m| m.visits).sum::<u32>(), 64);
            let mut taught = model.clone();
            taught.distill(&root.targets_with(rule).unwrap()).unwrap();
            assert_eq!(model.fit_outcome(root, rule), Ok(true));
            assert_eq!(model, taught);
        }
        assert_eq!(model.state().stream, stream);
    }
}
