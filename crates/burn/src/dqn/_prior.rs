//! A legal action can be excluded by the selector and still carry a
//! finite critic estimate. Preserve legal order for the host projection.

use super::{DataError, DecisionRule, Error, matrix, read};
use crate::Device;
use arbolearn::rl::Discrete;
use arbolearn::root::{PriorUpdate, PriorValue};
use burn::tensor::{Bool, Tensor};

pub(super) struct Priors {
    update: PriorUpdate,
    ends: Vec<usize>,
    slots: Vec<usize>,
    weights: Vec<f64>,
    width: usize,
}

impl Priors {
    pub fn new(update: PriorUpdate, rows: usize, width: usize) -> Result<Self, Error> {
        update.check_parameters().map_err(DataError::from)?;
        if update.value == PriorValue::Transfer {
            return Err(DataError::InvalidRule.into());
        }
        Ok(Self {
            update,
            width,
            ends: Vec::with_capacity(rows),
            slots: Vec::new(),
            weights: Vec::new(),
        })
    }

    // Called once per live decision after validating the legal slots.
    pub fn push<S>(
        &mut self,
        obs: &Discrete<S, usize>,
        rule: &impl DecisionRule<Discrete<S, usize>, usize>,
    ) -> Result<(), Error> {
        let mut supported = false;
        let base = self.ends.len() * self.width;
        for a in &obs.actions {
            let p = rule.prior(obs, a);
            if p < 0. || !p.is_finite() {
                return Err(DataError::InvalidRule.into());
            }
            supported |= p > 0.;
            self.slots.push(base + a);
            self.weights.push(p);
        }
        if !supported {
            return Err(DataError::NoActions.into());
        }
        self.ends.push(self.slots.len());
        Ok(())
    }

    // Cache only the immutable prior. Scores and targets must be evaluated
    // again after every optimizer update.
    pub fn upload(self, device: &Device) -> Result<PreparedPrior, Error> {
        Ok(match self.dense(device)? {
            Some(weights) => PreparedPrior::Device(self.update, Box::new(weights)),
            None => PreparedPrior::Host(self),
        })
    }

    fn project(
        &self,
        illegal: Tensor<2, Bool>,
        target: Tensor<2>,
        online: Option<Tensor<2>>,
    ) -> Result<Tensor<2>, Error> {
        let device = target.device();
        // Padded outputs are irrelevant. Live slots with zero prior
        // still need finite scores.
        let target = read(target.mask_fill(illegal.clone(), 0.))?;
        let online = online.map(|v| read(v.mask_fill(illegal, 0.))).transpose()?;
        let mut out = Vec::with_capacity(self.ends.len());
        let mut scores = Vec::new();
        let mut critic = Vec::new();
        let mut policy = Vec::new();
        let mut start = 0;
        for &end in &self.ends {
            let ids = self.slots.get(start..end).ok_or(Error::Dimensions)?;
            let prior = self.weights.get(start..end).ok_or(Error::Dimensions)?;
            start = end;
            critic.clear();
            scores.clear();
            for &i in ids {
                critic.push(f64::from(*target.get(i).ok_or(Error::Dimensions)?));
                if let Some(online) = &online {
                    scores.push(f64::from(*online.get(i).ok_or(Error::Dimensions)?));
                }
            }
            policy.resize(ids.len(), 0.);
            let v = if online.is_some() {
                self.update
                    .write_targets_with(&scores, &critic, prior, &mut policy)
            } else {
                self.update.write_targets(&critic, prior, &mut policy)
            }
            .map_err(DataError::from)?;
            out.push(v as f32);
        }
        Ok(matrix(out, 1, &device))
    }
}

impl Priors {
    // Stay on the learner device for ordinary tilts. A cap needs the
    // f64 root solve. Protect very small nonzero prior masses from
    // underflow, even if their action has by far the largest score.
    fn dense(&self, device: &Device) -> Result<Option<Tensor<2>>, Error> {
        let beta = self.update.inverse_temperature;
        // The f32 tensor tilt is exponential. The reciprocal solver uses
        // a scalar normalizer on the same compact action rows as a KL cap.
        if self.update.direction == arbolearn::root::KlDirection::PriorToPolicy
            || self.update.max_kl.is_some_and(|k| k > 0. && beta > 0.)
            || (self.update.max_kl != Some(0.) && beta != 0. && !(0.125..=4096.).contains(&beta))
        {
            return Ok(None);
        }
        let n = self
            .ends
            .len()
            .checked_mul(self.width)
            .ok_or(Error::Dimensions)?;
        let mut dense = vec![0_f32; n];
        let mut begin = 0;
        for &end in &self.ends {
            let w = self.weights.get(begin..end).ok_or(Error::Dimensions)?;
            let max = w.iter().copied().fold(0_f64, f64::max);
            let ids = self.slots.get(begin..end).ok_or(Error::Dimensions)?;
            for (&v, &slot) in w.iter().zip(ids) {
                let p = v / max;
                if v > 0. && p < 1e-10 {
                    return Ok(None);
                }
                *dense.get_mut(slot).ok_or(Error::Dimensions)? = p as f32;
            }
            begin = end;
        }
        Ok(Some(matrix(dense, self.width, device)))
    }
}

pub(super) enum PreparedPrior {
    Device(PriorUpdate, Box<Tensor<2>>),
    Host(Priors),
}

impl PreparedPrior {
    pub fn expected(
        &self,
        illegal: Tensor<2, Bool>,
        target: Tensor<2>,
        selector: impl FnOnce() -> Result<Option<Tensor<2>>, Error>,
    ) -> Result<Tensor<2>, Error> {
        let update = match self {
            Self::Device(update, _) => *update,
            Self::Host(priors) => priors.update,
        };
        let fixed = !arbolearn::root::BranchRule::from(update).uses_scores();
        let online = if fixed { None } else { selector()? };
        match self {
            Self::Device(_, weights) => Ok(Self::tensor(
                update,
                weights.as_ref().clone(),
                illegal,
                target,
                online,
                fixed,
            )),
            Self::Host(priors) => priors.project(illegal, target, online),
        }
    }

    fn tensor(
        update: PriorUpdate,
        prior: Tensor<2>,
        illegal: Tensor<2, Bool>,
        target: Tensor<2>,
        online: Option<Tensor<2>>,
        fixed: bool,
    ) -> Tensor<2> {
        let y = target.mask_fill(illegal.clone(), 0.);
        let mut bad = y.clone().is_finite().bool_not();
        let base = prior.clone().sum_dim(1);
        let (p, charge) = if fixed {
            (prior / base, None)
        } else {
            let q = if let Some(selector) = online {
                let v = selector.mask_fill(illegal, 0.);
                bad = bad.bool_or(v.clone().is_finite().bool_not());
                v
            } else {
                y.clone()
            };
            let excluded = prior.clone().equal_scalar(0.);
            let scores = q.mask_fill(excluded.clone(), f32::NEG_INFINITY);
            let gap = scores.clone() - scores.max_dim(1);
            let beta = update.inverse_temperature as f32;
            let z = gap * beta;
            let masses = prior * z.clone().exp();
            let sum = masses.clone().sum_dim(1);
            let p = masses / sum.clone();
            // For z = beta * (Q - max Q) the KL is
            // E_p[z] + log(sum b / sum b exp(z)). Use exactly the
            // same normalization in both terms. An overflowing negative
            // gap and excluded slots have no mass and no contribution.
            let charge = if update.value == PriorValue::Soft {
                let spread = z.clone().mask_fill(excluded, 0.).min_dim(1);
                let weighted = z.mask_fill(p.clone().equal_scalar(0.), 0.);
                let expectation = (p.clone() * weighted).sum_dim(1);
                let kl = ((base / sum).log() + expectation).clamp(0., f32::MAX);
                // Match the scalar bound KL <= (beta * range)^2 / 8
                // on nearly flat selectors. Include supported actions
                // whose tilted probability underflowed to zero.
                Some(kl.min_pair(spread.clone() * spread * 0.125) / beta)
            } else {
                None
            };
            (p, charge)
        };
        let mean = super::_root::expectation(p, y);
        let value = if let Some(c) = charge { mean - c } else { mean };
        value.mask_fill(bad.any_dim(1), f32::NAN)
    }
}
