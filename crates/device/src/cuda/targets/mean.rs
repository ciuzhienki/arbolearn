//! Choose the first pass separately from exact recovery. The full
//! reduction also works on its own, without any preceding kernel.
use super::{Buffer, CudaRootBatch, Mean, kernel};
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pass {
    General,
    Short,
    Tiled,
    Block,
}

impl CudaRootBatch {
    pub(super) fn average(
        &self,
        mean: Mean,
        full: bool,
        mask: Option<&Buffer>,
        status: Option<&Buffer>,
    ) {
        // The general kernel already short-circuits unique maxima.
        let paired_soft = full
            && self.selector.is_some()
            && mask.is_none()
            && status.is_none()
            && matches!(mean, Mean::Peak(t) if t > 0.);
        let pass = match (self.actions, self.value.len) {
            // Once a visit row needs a whole warp, the short pass no
            // longer packs several rows together. Skip its retry launch.
            (17..=32, _) if matches!(mean, Mean::Visits) => Pass::General,
            (1..=32, 2048..) if !matches!(mean, Mean::Peak(0.)) => Pass::Short,
            (33..=256, 1024..) if paired_soft => Pass::Tiled,
            // At 256 actions a warp can still keep the row in registers.
            // Longer rows benefit from computing exponentials in parallel.
            (512..=1024, ..=1024) if paired_soft => Pass::Block,
            _ => Pass::General,
        };
        self.launch_mean(mean, full, mask, status, pass);
    }

    pub(super) fn launch_mean(
        &self,
        mean: Mean,
        full: bool,
        mask: Option<&Buffer>,
        status: Option<&Buffer>,
        pass: Pass,
    ) {
        self.reduce(mean, full, mask, status, pass, true);
    }

    pub(super) fn reduce(
        &self,
        mean: Mean,
        full: bool,
        mask: Option<&Buffer>,
        status: Option<&Buffer>,
        pass: Pass,
        specialize: bool,
    ) {
        let c = &self.client;
        let inverse = match mean {
            Mean::Peak(t) => crate::kernel::rank::exact_inverse(t).unwrap_or(0.),
            _ => 0.,
        };
        let direct = specialize && inverse >= 1.;
        let split = pass != Pass::General;
        if pass == Pass::Short {
            let temperature = match mean {
                Mean::Peak(t) => t,
                _ => 0.,
            };
            let epsilon = match mean {
                Mean::Explore(e) => e,
                _ => 0.,
            };
            let selector = self
                .selector
                .as_ref()
                .filter(|_| !matches!(mean, Mean::Visits | Mean::Explore(1.)));
            let levels = self.actions.max(8).next_power_of_two().ilog2();
            let rows_per_block = 128usize >> levels;
            kernel::narrow::launch(
                c,
                CubeCount::Static(self.value.len.div_ceil(rows_per_block) as u32, 1, 1),
                CubeDim::new(c, 128),
                self.actions as u32,
                temperature,
                inverse,
                epsilon,
                f64::MAX,
                selector.unwrap_or(&self.scores).arg(),
                self.scores.arg(),
                self.counts.arg(),
                self.policy.arg(),
                self.value.arg(),
                mask.map(Buffer::arg).into(),
                status.map(Buffer::arg).into(),
                matches!(mean, Mean::Visits),
                matches!(mean, Mean::Peak(0.)),
                matches!(mean, Mean::Explore(_)),
                selector.is_some(),
                full,
                levels,
                direct,
            );
        }
        let epsilon = match mean {
            Mean::Visits => 0.,
            Mean::Explore(e) => e,
            Mean::Peak(t) => {
                if pass == Pass::Block {
                    debug_assert!(t > 0. && full && mask.is_none() && status.is_none());
                    debug_assert!(self.actions <= 1024);
                    kernel::wide_soft::launch(
                        c,
                        CubeCount::Static(self.value.len as u32, 1, 1),
                        CubeDim::new(c, 256),
                        self.actions as u32,
                        t,
                        inverse,
                        f64::MAX,
                        self.selector.as_ref().unwrap_or(&self.scores).arg(),
                        self.scores.arg(),
                        self.policy.arg(),
                        self.value.arg(),
                        self.actions.div_ceil(256),
                        direct,
                    );
                } else if pass == Pass::Tiled {
                    debug_assert!(t > 0. && full && mask.is_none() && status.is_none());
                    let stripes = self.actions.div_ceil(32).next_power_of_two();
                    kernel::tiled::launch(
                        c,
                        kernel::blocks(self.value.len, false),
                        CubeDim::new(c, 128),
                        self.actions as u32,
                        t,
                        inverse,
                        f64::MAX,
                        self.selector.as_ref().unwrap_or(&self.scores).arg(),
                        self.scores.arg(),
                        self.policy.arg(),
                        self.value.arg(),
                        stripes,
                        direct,
                    );
                }
                kernel::weighted::launch(
                    c,
                    kernel::blocks(self.value.len, split),
                    CubeDim::new(c, 128),
                    self.actions as u32,
                    t,
                    inverse,
                    f64::MAX,
                    self.selector.as_ref().unwrap_or(&self.scores).arg(),
                    self.scores.arg(),
                    self.policy.arg(),
                    self.value.arg(),
                    mask.map(Buffer::arg).into(),
                    status.map(Buffer::arg).into(),
                    split,
                    self.selector.is_some(),
                    t == 0.,
                    full,
                );
                return;
            }
        };
        let selector = self
            .selector
            .as_ref()
            .filter(|_| epsilon > 0. && epsilon < 1.);
        kernel::average::launch(
            c,
            kernel::blocks(self.value.len, split),
            CubeDim::new(c, 128),
            self.actions as u32,
            epsilon,
            f64::MAX,
            selector.unwrap_or(&self.scores).arg(),
            self.scores.arg(),
            self.counts.arg(),
            self.policy.arg(),
            self.value.arg(),
            mask.map(Buffer::arg).into(),
            status.map(Buffer::arg).into(),
            split,
            matches!(mean, Mean::Visits),
            selector.is_some(),
            full,
        );
    }
}
