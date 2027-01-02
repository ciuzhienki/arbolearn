//! Simultaneous calibration of root action gaps over a frozen search schedule.

use super::{ConfigError, check_risk};
use arbolearn::root::{Error, masked_argmax};

/// Split conformal calibration with **one score per root**. Freeze the predictor, the entire schedule of reads, the legal slot mapping, and the risk before collecting calibration roots. For each root supply all the reads, even those an early stop would skip. Reads within a root can be arbitrarily correlated. Calibration roots and the next root must be exchangeable.
///
/// At each read compare its greedy prediction with each truly better action.
/// The score covers the largest such gap error at **any** read. A large error on a low-ranked action which cannot improve on the winner has no effect. Given the rank bound in [`Self::finish`], every promotion at a new root preserves or improves the reference value and every remaining gain bound holds simultaneously with marginal probability at least `1 - risk`. The guarantee is marginal over the calibration data and one new root. Conditioning on stopping can change the risk.
/// Labels from an independent model protect its scores. A guarantee for true expected returns requires labels for those returns.
///
/// ```
/// use arbolearn_validation::SearchCalibration;
/// let mut calibration = SearchCalibration::new(0.1)?;
/// for i in 1..=16 {
///     let y = f64::from(i);
///     calibration.observe(&[y, y + 0.25], [&[y, y][..], &[y, y + 0.25]])?;
/// }
/// let guard = calibration.finish()?;
/// let mut review = guard.start(0);
/// assert!(review.observe(&[1., 1.1])? > 0.);
/// assert_eq!(review.action(), 0);
/// assert_eq!(review.observe(&[1., 2.])?, 0.);
/// assert_eq!(review.action(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct SearchCalibration {
    reads: usize,
    calibration: Calibration,
}

// Both decisions use the same split-conformal rank, with different scores.
struct Calibration {
    risk: f64,
    scores: Vec<f64>,
}

/// A frozen error radius. Start one [`SearchReview`] per new decision.
#[derive(Clone, Copy, Debug)]
pub struct SearchGuard {
    radius: f64,
    reads: usize,
}

/// Running recommendation for one root. Space is constant in the number of reads and actions. Supply the same legal actions in the same order at each read, even after the search has eliminated some candidates.
#[derive(Clone, Debug)]
pub struct SearchReview {
    guard: SearchGuard,
    width: Option<usize>,
    action: usize,
    gain: f64,
    agreed: bool,
}

/// A checkpoint from [`SearchReview::read`]. All fields refer to the same root and checkpoint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchReading {
    /// Incumbent after this forecast.
    pub action: usize,
    /// Remaining gain bound across all reads so far, as for [`SearchReview::observe`].
    pub potential: f64,
    /// Whether the tree also recommends this incumbent now.
    pub agreed: bool,
    /// Bound using only this forecast, when the last two reads agreed on the same incumbent and the latest estimate supplies a finite bound. It can exceed `potential` after a lead shrinks.
    pub confirmation: Option<f64>,
}

// For greedy slot g and any truly better a, the prediction gap q[g]-q[a] and the true gain y[a]-y[g] are both nonnegative. Their sum bounds the apparent advantage of an unsafe switch from a to g. It also bounds the remaining gain over g plus its lead over the nearest rival.
fn score<'a>(
    reference: &[f64],
    trace: impl IntoIterator<Item = &'a [f64]>,
    expected: usize,
) -> Result<(usize, f64), Error> {
    if reference.is_empty() {
        return Err(Error::NoDecision);
    }
    if !reference.iter().all(|y| y.is_finite()) {
        return Err(Error::NonFinite);
    }
    let mut reads = 0;
    let mut worst = 0_f64;
    for values in trace {
        if values.len() != reference.len() {
            return Err(Error::Dimensions);
        }
        let (best, peak) = masked_argmax(values, None, None)?;
        let label = *reference.get(best).ok_or(Error::Dimensions)?;
        for (&q, &y) in values.iter().zip(reference) {
            if y > label {
                worst = worst.max(upper(upper(peak, q), -upper(y, label)));
            }
        }
        reads += 1;
    }
    if reads == 0 || (expected != 0 && reads != expected) {
        return Err(Error::Dimensions);
    }
    Ok((reads, worst))
}

impl SearchCalibration {
    /// # Errors
    ///
    /// Requires a risk strictly between zero and one.
    pub fn new(risk: f64) -> Result<Self, ConfigError> {
        Ok(Self {
            reads: 0,
            calibration: Calibration::new(risk)?,
        })
    }

    /// Add one complete trace in the units of the acting player's return.
    /// Compare each forecast to the same reference action values under a fixed continuation. The number of legal actions can vary across roots.
    ///
    /// # Errors
    ///
    /// Rejects empty or incomplete traces, inconsistent widths and non-finite numbers without changing the accumulated calibration.
    pub fn observe<'a>(
        &mut self,
        reference: &[f64],
        trace: impl IntoIterator<Item = &'a [f64]>,
    ) -> Result<(), Error> {
        let (reads, score) = score(reference, trace, self.reads)?;
        self.calibration.scores.push(score);
        self.reads = reads;
        Ok(())
    }

    /// Select the `ceil((n + 1)(1 - risk))`-th smallest root score from
    /// `n` traces. If the rank is `n + 1`, use an infinite radius. Under exchangeable sampling, at most `floor((n + 1) risk)` of the possible held-out ranks exceed the selected value. Ties are conservative.
    ///
    /// # Errors
    ///
    /// Requires at least one complete trace.
    pub fn finish(self) -> Result<SearchGuard, Error> {
        Ok(SearchGuard {
            radius: self.calibration.radius()?,
            reads: self.reads,
        })
    }
}

impl Calibration {
    fn new(risk: f64) -> Result<Self, ConfigError> {
        check_risk(risk)?;
        Ok(Self {
            risk,
            scores: Vec::new(),
        })
    }

    fn radius(mut self) -> Result<f64, Error> {
        let n = self.scores.len();
        if n == 0 {
            return Err(Error::NoVisits);
        }
        let total = (n + 1) as f64;
        let p = self.risk * total;
        let mut misses = p.floor() as usize;
        // A product just below an integer can round up to it.
        if p.fract() == 0. && self.risk.mul_add(total, -p) < 0. {
            misses -= 1;
        }
        let radius = if misses == 0 {
            f64::INFINITY
        } else {
            *self
                .scores
                .select_nth_unstable_by(n - misses, f64::total_cmp)
                .1
        };
        Ok(radius)
    }
}

impl SearchGuard {
    /// Simultaneous upper bound on the greedy action's gap error against any action with a strictly larger reference value.
    #[must_use]
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Check simultaneous coverage on an independent, fully observed root.
    /// Keep these labels out of the search and its stopping decisions.
    ///
    /// # Errors
    ///
    /// As for [`SearchCalibration::observe`].
    pub fn covers<'a>(
        &self,
        reference: &[f64],
        trace: impl IntoIterator<Item = &'a [f64]>,
    ) -> Result<bool, Error> {
        Ok(score(reference, trace, self.reads)?.1 <= self.radius)
    }

    /// Keep the forecast maxima and every action that could strictly improve on the first maximum under simultaneous coverage. A covered mask contains at least one optimal slot. The final play can still be worse.
    ///
    /// Use a pre-search forecast as a single calibrated read, then discard the false slots before drawing candidates. Budget or prior pruning inside the retained set can remove its best action. Changing the search also changes later forecasts, which need separate calibration.
    /// The iterator is in slot order and needs no allocation.
    /// For a narrower pre-search mask calibrated only to retain an optimum, see [`CandidateCalibration`].
    ///
    /// ```
    /// use arbolearn_validation::SearchCalibration;
    /// let mut c = SearchCalibration::new(0.1)?;
    /// for _ in 0..12 {
    ///     c.observe(&[2., 3.], [&[3., 2.][..]])?;
    /// }
    /// let guard = c.finish()?;
    /// let q = [5., 1., 4.];
    /// let mask = guard.candidate_mask(&q)?;
    /// assert!(mask.eq([true, false, true]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires one finite forecast per legal slot, with at least one slot.
    pub fn candidate_mask<'a>(
        &self,
        values: &'a [f64],
    ) -> Result<impl ExactSizeIterator<Item = bool> + Clone + use<'a>, Error> {
        CandidateGuard(self.radius).candidate_mask(values)
    }

    /// Begin with an incumbent slot, for example the cheap policy's action.
    #[must_use]
    pub fn start(&self, incumbent: usize) -> SearchReview {
        SearchReview {
            guard: *self,
            width: None,
            action: incumbent,
            gain: f64::INFINITY,
            agreed: false,
        }
    }
}

/// Calibrate a pre-search set that retains at least one reference optimum. Freeze the one-step predictor and risk before collecting exchangeable labelled roots. Supply one forecast in legal slot order per root. A learned verifier protects its own winners, even when its ranking is wrong.
///
/// ```
/// use arbolearn_validation::CandidateCalibration;
/// let mut fit = CandidateCalibration::new(0.1)?;
/// for _ in 0..12 {
///     fit.observe(&[2., 3.], &[3., 2.])?;
/// }
/// let menu = fit.finish()?;
/// assert!(menu.candidate_mask(&[5., 3., 4.])?.eq([true, false, true]));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct CandidateCalibration(Calibration);

/// A frozen bound on the forecast gap to the best-predicted reference winner. This supports pruning only. Use [`SearchGuard`] for switching or stopping.
#[derive(Clone, Copy, Debug)]
pub struct CandidateGuard(f64);

impl CandidateCalibration {
    /// # Errors
    ///
    /// Requires a risk strictly between zero and one.
    pub fn new(risk: f64) -> Result<Self, ConfigError> {
        Calibration::new(risk).map(Self)
    }

    /// Add one complete one-step forecast and the corresponding labels. Among tied reference winners only the highest forecast matters.
    ///
    /// # Errors
    ///
    /// Rejects empty, mismatched or non-finite rows without recording a score.
    pub fn observe(&mut self, reference: &[f64], forecast: &[f64]) -> Result<(), Error> {
        if reference.len() != forecast.len() {
            return Err(Error::Dimensions);
        }
        let (_, best) = masked_argmax(reference, None, None)?;
        let (_, peak) = masked_argmax(forecast, None, None)?;
        let winner = reference
            .iter()
            .zip(forecast)
            .filter_map(|(&y, &q)| (y == best).then_some(q))
            .reduce(f64::max)
            .ok_or(Error::NoDecision)?;
        // The smallest radius retaining any reference winner. If the greedy move is suboptimal, the switch score also adds its loss.
        self.0.scores.push(upper(peak, winner));
        Ok(())
    }

    /// Freeze the radius using the same rank as [`SearchCalibration::finish`]. With marginal probability at least one minus the specified risk, the next mask retains at least one reference optimum. This claim concerns the candidate set before candidate sampling or budget clipping.
    ///
    /// # Errors
    ///
    /// Requires at least one labelled root.
    pub fn finish(self) -> Result<CandidateGuard, Error> {
        self.0.radius().map(CandidateGuard)
    }
}

impl CandidateGuard {
    /// The fitted radius in forecast units, infinite with too few labels.
    #[must_use]
    pub fn radius(&self) -> f64 {
        self.0
    }

    /// One boolean per legal slot. A singleton can be played directly. Keep the entire mask in a later search to preserve its coverage.
    ///
    /// # Errors
    ///
    /// Requires a nonempty row of finite forecasts.
    pub fn candidate_mask<'a>(
        &self,
        values: &'a [f64],
    ) -> Result<impl ExactSizeIterator<Item = bool> + Clone + use<'a>, Error> {
        let (_, peak) = masked_argmax(values, None, None)?;
        let radius = self.0;
        // The stored radius already rounds outwards. A correctly rounded difference cannot exceed a representable bound on its exact value. Expanding again would turn the smallest gap into a tie.
        Ok(values.iter().map(move |&q| peak - q <= radius))
    }
}

impl SearchReview {
    /// Current slot, initially the incumbent.
    #[must_use]
    pub fn action(&self) -> usize {
        self.action
    }

    /// Read the next checkpoint and return an upper bound on the improvement still possible over [`Self::action`]. Stop at zero, or when this bound cannot pay for the next increment of search in return units.
    ///
    /// Promote a greedy challenger only if its estimated advantage exceeds the calibrated radius. On a disagreement without a promotion, keep the previous bound (initially infinity). A recommendation matching the first predicted maximum gets a bound of the radius less its lead over the runner-up, clipped at zero. With simultaneous coverage every earlier bound stays valid, so the returned bound cannot grow.
    /// To require agreement with the tree and a fresh confirmation, use [`Self::read`] instead. A call to `observe` breaks consecutive agreement. Time is linear in the legal width and no allocation is needed.
    ///
    /// # Errors
    ///
    /// Rejects an invalid incumbent, a changed width, a non-finite value, or a read past the declared schedule. An error leaves the review intact.
    pub fn observe(&mut self, values: &[f64]) -> Result<f64, Error> {
        Ok(self.advance(None, values)?.potential)
    }

    /// Observe the tree's own recommended slot alongside the forecast. Reject a proposed stop when [`SearchReading::agreed`] is false. To check a proposal again, advance to the next scheduled read and compare [`SearchReading::confirmation`] to the cost of continuing. Two agreeing reads can share the same error. They do not provide independent evidence.
    ///
    /// ```
    /// use arbolearn_validation::SearchCalibration;
    /// let mut calibration = SearchCalibration::new(0.1)?;
    /// for _ in 0..15 {
    ///     calibration.observe(&[0., 1.], [&[0., 0.][..], &[0., 0.]])?;
    /// }
    /// let mut review = calibration.finish()?.start(0);
    /// let first = review.read(0, &[3., 0.])?;
    /// assert!(first.agreed && first.potential == 0.);
    /// let next = review.read(0, &[0.25, 0.])?;
    /// assert_eq!(next.potential, 0.);
    /// assert!(next.confirmation.is_some_and(|gain| gain >= 0.75));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As for [`Self::observe`]. Also rejects an out-of-range recommendation. Errors leave the review unchanged.
    pub fn read(&mut self, played: usize, values: &[f64]) -> Result<SearchReading, Error> {
        if played >= values.len() {
            return Err(Error::Dimensions);
        }
        self.advance(Some(played), values)
    }

    fn advance(&mut self, played: Option<usize>, values: &[f64]) -> Result<SearchReading, Error> {
        if self.guard.reads == 0 || self.width.is_some_and(|n| n != values.len()) {
            return Err(Error::Dimensions);
        }
        let previous = self.action;
        let old = *values.get(previous).ok_or(Error::Dimensions)?;
        let (best, peak) = masked_argmax(values, None, None)?;
        let radius = self.guard.radius;
        if upper(old, peak) < -radius {
            self.action = best;
        }
        let latest = if self.action == best {
            let rival = values
                .iter()
                .enumerate()
                .filter_map(|(i, &q)| (i != best).then_some(q))
                .reduce(f64::max);
            rival.map_or(0., |next| upper(upper(next, peak), -radius).max(0.))
        } else {
            f64::INFINITY
        };
        let agreed = played == Some(self.action);
        let confirmation = (agreed && self.agreed && self.action == previous && latest.is_finite())
            .then_some(latest);
        self.gain = self.gain.min(latest);
        self.agreed = agreed;
        self.width = Some(values.len());
        self.guard.reads -= 1;
        Ok(SearchReading {
            action: self.action,
            potential: self.gain,
            agreed,
            confirmation,
        })
    }
}

// Round outwards even when the exact difference of finite inputs overflows.
fn upper(a: f64, b: f64) -> f64 {
    if a == b { 0. } else { (a - b).next_up() }
}
