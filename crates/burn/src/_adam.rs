//! Consecutive coordinates share the same Adam update. Split only at the policy boundary when decay is active. Fold the finite check into the pass over the moments. Keep bias correction common to CPU and CUDA.

#[cfg(any(feature = "cpu-fast", feature = "cuda-fast", feature = "cube-adam"))]
use crate::Error;
use burn::optim::ModuleOptimizer;

mod check;
pub(crate) mod parameters;
pub(crate) use check::{Losses, backward, checked_loss, require_model_gradient};

// Stock Burn, checkpoint resumes and specialized steps use the same moments.
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPSILON: f32 = 1e-5;

// Emit single-precision literals once when preparing the NVRTC module. Keep the original CUDA step layout and arithmetic order.
#[cfg(any(feature = "cuda-fast", test))]
pub(crate) fn cuda_source() -> String {
    format!(
        "#define ADAM_BETA1 {BETA1:?}f\n#define ADAM_BETA2 {BETA2:?}f\n{}",
        include_str!("_adam.cu")
    )
}

fn defaults() -> burn::optim::AdamConfig {
    burn::optim::AdamConfig::new()
        .with_beta_1(BETA1)
        .with_beta_2(BETA2)
        .with_epsilon(EPSILON)
        .with_amsgrad(false)
}

#[cfg(feature = "cube-adam")]
mod cube;
#[cfg(feature = "profile-rolling")]
pub(crate) use cube::rolling;
#[cfg(feature = "profile-rolling")]
pub(crate) mod bridge;
mod fused;

/// All Burn learners, including checkpoint reloads, use the same Adam configuration and the same serialized AdamState.
pub(crate) fn optimizer() -> ModuleOptimizer {
    ModuleOptimizer::from(fused::Fused::default())
}

// Only fresh fits over a private snapshot can defer parameter writes.
// Its derived Module::map does not read updated values before it returns.
// Never return an unflushed model, including at a target sync boundary.
#[cfg(feature = "profile-graph")]
pub(crate) fn new_fit<M: crate::_capture::Snapshot>() -> impl FnMut(
    &mut crate::_parallel::Pending,
    M,
    &mut ModuleOptimizer,
    f64,
    burn::tensor::Tensor<1>,
) -> Result<M, crate::Error> {
    #[cfg(feature = "cube-adam")]
    {
        let (queue, mut flush) = cube::Queue::new();
        let mut first = Some(queue);
        move |pending, model, optimizer, rate, loss| {
            if let Some(queue) = first.take() {
                let mut opt = fused::Fused::default();
                opt.1 = queue;
                *optimizer = opt.into();
            }
            let next = pending.step(model, optimizer, rate, loss)?;
            flush();
            Ok(next)
        }
    }
    #[cfg(not(feature = "cube-adam"))]
    crate::_parallel::Pending::step
}

#[cfg(feature = "cpu-fast")]
use std::ops::Range;

// Bias correction for the default Burn Adam optimizer. Fold the square root of the second correction into both numerator and epsilon.
#[cfg(any(feature = "cpu-fast", feature = "cuda-fast", feature = "cube-adam"))]
pub(crate) fn correction(step: usize) -> Result<(f32, f32), Error> {
    let t = i32::try_from(step).map_err(|_| Error::Dimensions)?;
    if cfg!(feature = "adam-bias-f64") {
        // Use the same rounded betas as the moments. Subtracting a power
        // near one amplifies the roundoff from repeated f32 squaring.
        let bias = (1. - f64::from(BETA2).powi(t)).sqrt();
        let scale = bias / (1. - f64::from(BETA1).powi(t));
        return Ok((scale as f32, (f64::from(EPSILON) * bias) as f32));
    }
    let bias = (1. - BETA2.powi(t)).sqrt();
    Ok((bias / (1. - BETA1.powi(t)), EPSILON * bias))
}

#[cfg(all(
    test,
    any(feature = "cpu-fast", feature = "cuda-fast", feature = "cube-adam")
))]
#[test]
fn correction_keeps_the_configured_betas_and_epsilon() -> Result<(), Error> {
    let (mut first, mut second) = (1., 1.);
    for t in 1..=128 {
        first *= f64::from(BETA1);
        second *= f64::from(BETA2);
        let expected = if cfg!(feature = "adam-bias-f64") {
            // Independent products check the initial steps where cancellation is worst.
            let bias = (1_f64 - second).sqrt();
            (
                (bias / (1. - first)) as f32,
                (f64::from(EPSILON) * bias) as f32,
            )
        } else {
            let bias = (1. - BETA2.powi(t)).sqrt();
            (bias / (1. - BETA1.powi(t)), EPSILON * bias)
        };
        assert_eq!(correction(t as usize)?, expected, "step {t}");
    }
    let last = i32::MAX as usize;
    assert_eq!(correction(last)?, (1., EPSILON));
    assert!(matches!(correction(last + 1), Err(Error::Dimensions)));
    Ok(())
}

#[cfg(feature = "cpu-fast")]
#[derive(Clone, Copy)]
pub(super) struct Step {
    pub rate: f32,
    pub correction: f32,
    pub eps: f32,
    pub shrink: f32,
}

#[cfg(feature = "cpu-fast")]
impl Step {
    #[inline(always)]
    pub fn one(self, m: &mut f32, v: &mut f32, g: f32, w: f32, policy: bool) -> f32 {
        *m = BETA1 * *m + (1. - BETA1) * g;
        *v = BETA2 * *v + (1. - BETA2) * (g * g);
        let next = w - self.rate * ((*m * self.correction) / (v.sqrt() + self.eps));
        if policy && self.shrink != 0. {
            next - self.shrink * w
        } else {
            next
        }
    }

    pub fn dense(
        self,
        w: &mut [f32],
        m: &mut [f32],
        v: &mut [f32],
        g: &[f32],
        policy: Range<usize>,
    ) -> bool {
        assert_eq!(m.len(), w.len());
        assert_eq!(v.len(), w.len());
        assert_eq!(g.len(), w.len());
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: The CPU supports AVX2. All tensor accesses are checked.
            return unsafe { self.wide(w, m, v, g, policy) };
        }
        self.apply(w, m, v, g, policy)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn wide(
        self,
        w: &mut [f32],
        m: &mut [f32],
        v: &mut [f32],
        g: &[f32],
        policy: Range<usize>,
    ) -> bool {
        self.apply(w, m, v, g, policy)
    }

    #[inline(always)]
    #[allow(
        clippy::indexing_slicing,
        reason = "dense checks all lengths before the vectorized loop"
    )]
    fn apply(
        self,
        w: &mut [f32],
        m: &mut [f32],
        v: &mut [f32],
        g: &[f32],
        policy: Range<usize>,
    ) -> bool {
        let len = w.len();
        let mut run = |range: Range<usize>, decay| {
            let x = &mut w[range.clone()];
            let a = &mut m[range.clone()];
            let b = &mut v[range.clone()];
            let d = &g[range];
            let mut overflow = 0u32;
            for i in 0..x.len() {
                x[i] = self.one(&mut a[i], &mut b[i], d[i], x[i], decay);
                overflow |= u32::from(!b[i].is_finite());
            }
            overflow == 0
        };
        if self.shrink == 0. {
            run(0..len, false)
        } else {
            run(0..policy.start, false) && run(policy.clone(), true) && run(policy.end..len, false)
        }
    }
}

#[cfg(all(test, feature = "cpu-fast"))]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn all_boundaries_match_an_isolated_coordinate() {
        for n in 0..=87 {
            for start in 0..=n {
                for shrink in [0., 0.002] {
                    let step = Step {
                        rate: 0.002,
                        correction: 0.81,
                        eps: 1e-6,
                        shrink,
                    };
                    let policy = start..(n + start) / 2;
                    let mut w = vec![0.5; n];
                    let mut m = vec![0.75; n];
                    let mut v = vec![0.1; n];
                    let g: Vec<_> = (0..n).map(|i| (i as f32 - 32.) / 16.).collect();
                    assert!(step.dense(&mut w, &mut m, &mut v, &g, policy.clone()));
                    for i in 0..n {
                        let (mut a, mut b) = (0.75, 0.1);
                        let x = step.one(&mut a, &mut b, g[i], 0.5, policy.contains(&i));
                        assert_eq!((w[i], m[i], v[i]), (x, a, b));
                    }
                }
            }
        }
    }

    #[test]
    fn vector_lanes_and_tail_report_overflow() {
        let step = Step {
            rate: 0.002,
            correction: 0.81,
            eps: 1e-6,
            shrink: 0.1,
        };
        for i in 0..127 {
            let mut g = [1.; 127];
            g[i] = f32::MAX;
            assert!(!step.dense(&mut [1.; 127], &mut [0.; 127], &mut [0.; 127], &g, 13..86));
        }
    }
}
