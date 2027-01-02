//! Select one frozen controller per cost ceiling. Reuse a single
//! search trace per observation even when the reference can change.

use super::{PairedGate, Panel, PanelError, Screen, evidence::Evidence};
use arbolearn::root;

struct Tier {
    ceiling: u32,
    first: usize,
    end: usize,
    // Candidate-major. Comparisons against slot zero are in Panel.
    extra: Vec<Evidence>,
}

/// A streaming comparison against the incumbent of the previous budget.
/// The first tier uses controller zero. Keep the original controller
/// order for each observation. See [`PairedGate::budget_panel`].
pub struct BudgetPanel {
    base: Panel,
    tiers: Vec<Tier>,
    log_threshold: f64,
}

/// Choice at one cost ceiling. Indices refer to the original list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetChoice {
    /// Maximum allowed cost. The selected controller can be cheaper.
    pub ceiling: u32,
    /// The previous selection, initially zero.
    pub incumbent: usize,
    /// The selected controller. A tie retains the earlier index.
    pub index: usize,
    /// Paired evidence against the incumbent, only for a promotion.
    pub log_evidence: Option<f64>,
}

impl PairedGate {
    /// Predeclare frozen controllers in order of nondecreasing cost,
    /// for example several readers at each successive search budget.
    /// Evaluate each controller once per trial. Within a tier every
    /// challenger faces the **same** previous incumbent. Choose the
    /// highest scoring admitted controller or keep the incumbent.
    ///
    /// The assumptions of [`Self::select`] apply. Divide the family risk
    /// by the number of possible challenger and incumbent pairs, including
    /// incumbents that would have won on different data. This covers every
    /// tier and observation prefix together. The bound concerns expected
    /// returns under that trial distribution. Individual choices and
    /// finite test scores can still get worse. Storage is quadratic in
    /// the controller count and independent of the number of observations.
    ///
    /// `Panel` tests every candidate against the first controller only.
    /// Use it when that fixed comparison suffices.
    ///
    /// ```
    /// use arbolearn_validation::PairedGate;
    /// let mut panel = PairedGate::new(0. ..=1.,0.05)?.budget_panel(&[8,8,32,128])?;
    /// for _ in 0..128 {
    ///     panel.observe(&[0.,0.5,0.5,1.])?;
    /// }
    /// let budget=panel.choices()?;
    /// assert_eq!(budget.iter().map(|b| b.index).collect::<Vec<_>>(),[1,1,3]);
    /// # Ok::<(),Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects empty or decreasing cost lists and unrepresentable storage.
    pub fn budget_panel(self, costs: &[u32]) -> Result<BudgetPanel, PanelError> {
        if let Some(i) = costs.windows(2).position(|w| w.first() > w.last()) {
            return Err(PanelError::DecreasingCost { index: i + 1 });
        }
        let base = self.panel(costs.len())?;
        let mut tests = costs.len() - 1;
        let mut tiers = Vec::new();
        let mut first = 0_usize;
        for group in costs.chunk_by(|x, y| x == y) {
            let ceiling = group.first().copied().ok_or(PanelError::Empty)?;
            let end = first + group.len();
            let count = first
                .saturating_sub(1)
                .checked_mul(group.len())
                .ok_or(PanelError::Capacity)?;
            tests = tests.checked_add(count).ok_or(PanelError::Capacity)?;
            let mut extra = Vec::new();
            extra
                .try_reserve_exact(count)
                .map_err(|_| PanelError::Capacity)?;
            extra.resize_with(count, || Evidence::new(self.high - self.low, self.margin));
            tiers.try_reserve(1).map_err(|_| PanelError::Capacity)?;
            tiers.push(Tier {
                ceiling,
                first,
                end,
                extra,
            });
            first = end;
        }
        let log_threshold = (tests.max(1) as f64).ln() - self.risk.ln();
        Ok(BudgetPanel {
            base,
            tiers,
            log_threshold,
        })
    }
}

impl BudgetPanel {
    /// The comparisons against the original fallback alone.
    /// Its threshold is for the fixed reference analysis. Choose the
    /// reference convention before inspecting any validation scores.
    pub fn baseline(&self) -> &Panel {
        &self.base
    }

    /// Number of complete observations.
    pub fn rows(&self) -> u64 {
        self.base.rows()
    }

    /// Minimum log evidence for a switch at any tier.
    pub fn log_threshold(&self) -> f64 {
        self.log_threshold
    }

    /// Add one paired score per controller, atomically.
    ///
    /// # Errors
    ///
    /// As for [`Panel::observe`]. A rejected observation changes no test.
    pub fn observe(&mut self, scores: &[f64]) -> Result<(), PanelError> {
        self.base.observe(scores)?;
        for tier in &mut self.tiers {
            if tier.extra.is_empty() {
                continue;
            }
            let (prior, group) = scores.split_at(tier.first);
            for (&score, row) in group
                .iter()
                .zip(tier.extra.chunks_exact_mut(tier.first - 1))
            {
                for (test, &old) in row.iter_mut().zip(prior.iter().skip(1)) {
                    test.observe(score - old);
                }
            }
        }
        Ok(())
    }

    /// Read the full sequence at the current prefix. A later observation
    /// may change earlier choices. Use independent trials for evaluation.
    ///
    /// # Errors
    ///
    /// Returns [`root::Error::NoVisits`] before the first observation.
    pub fn choices(&self) -> Result<Vec<BudgetChoice>, root::Error> {
        let screen = self.base.screen()?;
        let mut best = screen.branches().first().ok_or(root::Error::NoVisits)?;
        let mut result = Vec::with_capacity(self.tiers.len());
        for tier in &self.tiers {
            let incumbent = best.action;
            let mut log_evidence = None;
            let candidates = screen
                .branches()
                .split_at(tier.end)
                .0
                .split_at(tier.first)
                .1;
            for candidate in candidates {
                if candidate.value > best.value
                    && let Some(log) = tier.log(&screen, candidate.action, incumbent)
                    && log >= self.log_threshold
                {
                    best = candidate;
                    log_evidence = Some(log);
                }
            }
            result.push(BudgetChoice {
                ceiling: tier.ceiling,
                incumbent,
                index: best.action,
                log_evidence,
            });
        }
        Ok(result)
    }
}

impl Tier {
    fn log(&self, screen: &Screen, candidate: usize, incumbent: usize) -> Option<f64> {
        if incumbent == 0 {
            return screen.log_evidence(candidate);
        }
        let pos = (candidate - self.first) * (self.first - 1) + (incumbent - 1);
        self.extra.get(pos).map(Evidence::log)
    }
}
