//! Share the simulator boundary and a single policy and critic pass across sampled and enumerated actions.

use super::{Error, Prediction, Proposal, predict, predicted_edge};
use crate::model::{Prediction as Node, Transition};
use crate::rl::{End, Step, returns::Lambda};
use crate::sampled;

pub(super) struct Batch<S, K, P> {
    steps: Vec<(Step<S>, K)>,
    gamma: f64,
    live: Vec<Prediction<P>>,
}

impl<S, K, P> Batch<S, K, P> {
    // K carries per-child data such as a candidate seed. Keep it aligned even at cuts and terminals.
    pub fn new<D, M: Proposal<S, Parameters = P>>(
        steps: Vec<(Step<S>, K)>,
        gamma: f64,
        model: &mut M,
    ) -> Result<Self, Error<D, M::Error>> {
        let states = steps
            .iter()
            .filter(|(s, _)| s.backup(gamma).discount > 0.)
            .map(|(s, _)| &s.observation)
            .collect::<Vec<_>>();
        let mut live = Vec::with_capacity(states.len());
        if !states.is_empty() {
            predict(model, &states, &mut live)?;
        }
        Ok(Self { steps, gamma, live })
    }

    pub fn resolve<H, A, D, E>(
        self,
        trace: Lambda,
        out: &mut Vec<Transition<H, A, f64>>,
        mut decision: impl FnMut(S, K, Prediction<P>) -> Result<Node<H, A, f64>, Error<D, E>>,
    ) -> Result<(), Error<D, E>> {
        let mut rows = self.live.into_iter();
        for (step, key) in self.steps {
            let mut edge = step.backup(self.gamma);
            let child = if edge.discount == 0. {
                Node::Terminal(0.)
            } else {
                let prediction = rows.next().ok_or(sampled::Error::InconsistentInformation)?;
                if step.end == End::Truncated {
                    Node::Terminal(prediction.value)
                } else {
                    edge = predicted_edge(&step, self.gamma, trace, prediction.value);
                    if edge.discount == 0. {
                        Node::Terminal(0.)
                    } else {
                        decision(step.observation, key, prediction)?
                    }
                }
            };
            out.push(Transition {
                reward: edge.reward,
                discount: edge.discount,
                child,
            });
        }
        Ok(())
    }
}
