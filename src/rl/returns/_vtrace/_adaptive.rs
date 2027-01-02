//! Carry the centered state correction along the same horizon blocks as Q.

use super::*;
use crate::rl::returns::{
    _adaptive::{Blocks, LeafDiscounts},
    Forecast, ReturnPlan,
};
use crate::root::policy_mean;
use crate::utility::Prefix;

impl ReturnPlan {
    /// State targets and advantages for each start, using this mixture in
    /// place of the fixed decay in [`super::vtrace`]. Each recorded action
    /// contributes its **current** likelihood ratio, including a terminal
    /// action. For fitted GAE return [`VTrace::on_policy`] from `estimate`.
    ///
    /// Pass a chronological stream. Callbacks run once in reverse order as
    /// in [`super::vtrace`]. An option counts as one decision. Use the same
    /// per-primitive gamma that produced its step. At an external cut supply
    /// the final observation's value before reset. A closed edge needs none.
    ///
    /// # Errors
    ///
    /// As for [`super::vtrace`]. Only horizons with positive mass contribute.
    ///
    /// ```
    /// use arbolearn::rl::{Step, Transition, returns::{ReturnFit, VTrace}};
    /// use std::num::NonZeroUsize;
    /// let rows = [Transition { observation: 0, action: (), info: 4.,
    ///     next: Step::terminal(1, 6.) }];
    /// let plan = ReturnFit::<f64>::new(NonZeroUsize::new(4).unwrap()).freeze();
    /// let labels = plan.vtrace(&rows, 0.9, |r| VTrace::on_policy(r.info), |_, _| 0.)?;
    /// assert_eq!(labels[0].advantage, 2.);
    /// # Ok::<(), arbolearn::rl::returns::Error>(())
    /// ```
    pub fn vtrace<O, A, R: Utility, I>(
        &self,
        rows: &[Transition<O, A, R, I>],
        gamma: f64,
        mut estimate: impl FnMut(&Transition<O, A, R, I>) -> VTrace<R>,
        mut bootstrap: impl FnMut(usize, &O) -> R,
    ) -> Result<Vec<Advantage<R>>, Error> {
        self.states(
            rows,
            gamma,
            |row| estimate(row).uncharged(row.next.continuation(), gamma),
            |i, obs| Ok(bootstrap(i, obs)),
            None,
        )
    }

    /// Compute [`Self::vtrace`] with a frozen policy. Query each current
    /// decision and each required final observation once. Seeds, action
    /// probabilities and optional policy charges follow [`super::reanalyze_vtrace`].
    /// For action values with a correction on the next action use [`Self::reanalyze`].
    ///
    /// # Errors
    ///
    /// As for [`super::reanalyze_vtrace`], checking each active horizon.
    pub fn reanalyze_vtrace<
        O,
        A,
        R: Utility,
        I,
        E: Into<PolicyEstimate<R>>,
        T: PolicyEvaluator<O, A, E> + ?Sized,
    >(
        &self,
        rows: &[Transition<O, A, R, I>],
        target: &mut T,
        gamma: f64,
        seed: u64,
        batch_limit: Option<NonZeroUsize>,
        behavior: impl FnMut(&I) -> f64,
    ) -> Result<Vec<Advantage<R>>, TraceError<T::Error>> {
        let config = TraceConfig {
            gamma,
            seed,
            batch_limit,
            ..Default::default()
        };
        self.refresh_states(rows, target, config, behavior, None)
    }

    /// Save every candidate **state** target for [`crate::rl::returns::ReturnFit::observe`].
    /// Supply an independent reference from the initial state under the
    /// target policy, including any policy charges. All candidates share
    /// the queries and stopping rules of [`Self::reanalyze_vtrace`].
    ///
    /// # Errors
    ///
    /// Validates the same inputs as [`Self::reanalyze_vtrace`] and requires
    /// finite state targets even for currently inactive horizons.
    pub fn reanalyze_vtrace_forecasts<
        O,
        A,
        R: Utility,
        I,
        E: Into<PolicyEstimate<R>>,
        T: PolicyEvaluator<O, A, E> + ?Sized,
    >(
        &self,
        rows: &[Transition<O, A, R, I>],
        target: &mut T,
        gamma: f64,
        seed: u64,
        batch_limit: Option<NonZeroUsize>,
        behavior: impl FnMut(&I) -> f64,
    ) -> Result<Vec<Forecast<R>>, TraceError<T::Error>> {
        let config = TraceConfig {
            gamma,
            seed,
            batch_limit,
            ..Default::default()
        };
        let mut forecasts = Vec::with_capacity(rows.len());
        self.refresh_states(rows, target, config, behavior, Some(&mut forecasts))?;
        Ok(forecasts)
    }

    fn refresh_states<
        O,
        A,
        R: Utility,
        I,
        E: Into<PolicyEstimate<R>>,
        T: PolicyEvaluator<O, A, E> + ?Sized,
    >(
        &self,
        rows: &[Transition<O, A, R, I>],
        target: &mut T,
        config: TraceConfig,
        behavior: impl FnMut(&I) -> f64,
        forecasts: Option<&mut Vec<Forecast<R>>>,
    ) -> Result<Vec<Advantage<R>>, TraceError<T::Error>> {
        discount(config.gamma)?;
        let Predictions {
            mut snapshots,
            mut final_values,
        } = predictions(rows, target, config, behavior)?;
        self.states(
            rows,
            config.gamma,
            move |_| snapshots.pop().ok_or_else(missing),
            move |_, _| final_values.pop().ok_or_else(missing),
            forecasts,
        )
    }

    fn states<O, A, R: Utility, I, E: From<Error>>(
        &self,
        rows: &[Transition<O, A, R, I>],
        gamma: f64,
        estimate: impl FnMut(&Transition<O, A, R, I>) -> Result<(Prepared<R>, PolicyCost), E>,
        bootstrap: impl FnMut(usize, &O) -> Result<R, E>,
        forecasts: Option<&mut Vec<Forecast<R>>>,
    ) -> Result<Vec<Advantage<R>>, E> {
        let (first, mut last) = self.active();
        if forecasts.is_some() {
            last = self.weights().last().map_or(1, |(n, _)| n);
        } else if last == 1 || first >= rows.len() {
            return scan(
                rows,
                gamma,
                Lambda(f64::from(last > 1)),
                estimate,
                bootstrap,
            );
        }
        let samples = visit(rows, gamma, estimate, bootstrap, |sample, _| {
            Ok((Continuation::new(R::zero()), sample))
        })?;
        self.combine_states(&samples, last, forecasts)
            .map_err(E::from)
    }

    fn combine_states<R: Utility>(
        &self,
        rows: &[Sample<R>],
        last: usize,
        mut forecasts: Option<&mut Vec<Forecast<R>>>,
    ) -> Result<Vec<Advantage<R>>, Error> {
        let training = forecasts.is_none();
        let mut labels = Vec::with_capacity(if training { rows.len() } else { 0 });
        let mut blocks = Blocks::new(self, last, rows.len());
        let mut targets = Vec::new();
        let mut advantages = Vec::new();
        let mut discounts = LeafDiscounts::new();
        for (start, &sample) in rows.iter().enumerate().rev() {
            targets.clear();
            advantages.clear();
            let mut immediate = None;
            blocks.push(
                Centered::new(sample)?,
                sample.cut,
                Centered::then,
                |path, width, mass| {
                    if training && mass == 0. {
                        return Ok(());
                    }
                    let label = if width == 1 || sample.cut {
                        *immediate.get_or_insert_with(|| sample.immediate(training))
                    } else {
                        path.label(sample.current.value, training)
                    };
                    let label = match label {
                        Err(Error::NonFinite) => {
                            recover(rows, start, width, sample.current.value, training)?
                        }
                        other => other?,
                    };
                    if training {
                        advantages.push((mass, label.advantage));
                    } else {
                        discounts.record(targets.len(), path.absolute.scaled_discount(1.))?;
                    }
                    targets.push((mass, label.target));
                    Ok(())
                },
            )?;
            let target = finite(policy_mean(targets.iter().copied()))?;
            if let Some(out) = &mut forecasts {
                out.push(self.snapshot(&targets, target, &discounts));
            } else {
                let advantage = finite(policy_mean(advantages.iter().copied()))?;
                labels.push(Advantage { target, advantage });
            }
        }
        labels.reverse();
        if let Some(out) = forecasts {
            out.reverse();
        }
        Ok(labels)
    }
}

impl<R: Utility> Sample<R> {
    fn immediate(self, training: bool) -> Result<Advantage<R>, Error> {
        if training {
            return self.label(None, Lambda(0.)).map(|(_, label)| label);
        }
        // Calibration observes absolute state values. Its corresponding
        // centered value can lie outside the representable range.
        let target = if self.current.ratio == 1. && self.cost.is_zero() {
            crate::rl::returns::one_step(self.step, self.base)?
        } else {
            finite(self.backup(Continuation::new(self.base))?.value())?
        };
        Ok(Advantage {
            target,
            advantage: R::zero(),
        })
    }
}

// A_t = rho (r - cost + d V_next - V_t) + (rho d) A_next.
// A large baseline can hide a small advantage. Conversely, the product
// of rounded discounts can keep a spurious contribution from a large
// interior baseline when two centered blocks meet. Carry the absolute
// path too so a unit ratio removes that baseline before any join.
#[derive(Clone, Copy)]
struct Centered<R> {
    absolute: Prefix<R>,
    relative: Prefix<R>,
    absolute_scale: R,
    relative_scale: R,
    leaf: R,
    overflow: bool,
}

impl<R: Utility> Centered<R> {
    fn new(sample: Sample<R>) -> Result<Self, Error> {
        let Sample {
            step,
            current,
            cost,
            base,
            ..
        } = sample;
        let mut overflow = false;
        let mut path = |reward: Continuation<R>| {
            let mut prefix = Prefix::new();
            if crate::root::finite(reward.high) {
                prefix.add_reward(reward.high);
                if reward.low != R::zero() {
                    prefix.add_reward(reward.low);
                }
            } else {
                overflow = true;
            }
            prefix.discount_by(current.discount);
            prefix
        };
        let zero = Continuation::new(R::zero());
        let intercept = if current.ratio == 1. && cost.is_zero() {
            Continuation::new(step.reward)
        } else {
            sample.backup(zero)?
        };
        let delta = if current.ratio == 0. {
            zero
        } else {
            current.charged::<true>(Continuation::new(base), step, cost)?
        };
        Ok(Self {
            absolute: path(intercept),
            relative: path(delta),
            absolute_scale: intercept.high,
            relative_scale: delta.high,
            leaf: base,
            overflow,
        })
    }

    fn then(self, next: Self) -> Self {
        // The two paths have the same continuation coefficient. Carry
        // each sum of discounted magnitudes in its own coordinates.
        // ZeroSum stores just one signed word, so read its absolute value.
        let scale = |a: R, b: R| {
            R::from_coordinates(|p| a.of(p).abs() + self.absolute.scaled_discount(b.of(p).abs()))
        };
        Self {
            absolute: self.absolute.then(next.absolute),
            relative: self.relative.then(next.relative),
            absolute_scale: scale(self.absolute_scale, next.absolute_scale),
            relative_scale: scale(self.relative_scale, next.relative_scale),
            leaf: next.leaf,
            overflow: self.overflow || next.overflow,
        }
    }

    fn label(self, value: R, training: bool) -> Result<Advantage<R>, Error> {
        if self.overflow {
            return Err(Error::NonFinite);
        }
        let total = self.absolute.join(Continuation::new(self.leaf));
        let delta = self.relative.join(Continuation::new(R::zero()));
        // Use the smaller sum of magnitudes before the single final
        // shift by the baseline. A small or zero baseline alone says
        // nothing about cancellation between the reward and bootstrap.
        let choose = |absolute: R, relative: R| {
            R::from_coordinates(|p| {
                let scale = self.absolute_scale.of(p).abs()
                    + self.absolute.scaled_discount(self.leaf.of(p).abs());
                if self.relative_scale.of(p).abs() < scale {
                    relative.of(p)
                } else {
                    absolute.of(p)
                }
            })
        };
        let restored = delta.plus(Continuation::new(value));
        let target = finite(choose(total.value(), restored.value()))?;
        let advantage = if training {
            let alternative = total.plus(Continuation::new(value.scaled(-1.)));
            finite(choose(alternative.value(), delta.value()))?
        } else {
            R::zero()
        };
        Ok(Advantage { target, advantage })
    }
}

// A local TD error or a partial block can overflow at an inactive
// depth. Expand just this requested segment into ordinary edges for
// the same scaled reverse backup used by the action targets.
#[cold]
fn recover<R: Utility>(
    rows: &[Sample<R>],
    start: usize,
    width: usize,
    value: R,
    training: bool,
) -> Result<Advantage<R>, Error> {
    let mut edges = Vec::new();
    let mut leaf = R::zero();
    for row in rows.iter().skip(start).take(width) {
        let p = row.current;
        leaf = row.base;
        if p.discount.is_subnormal() {
            // Clipping the task discount precedes applying gamma. Preserve
            // the resulting subnormal edge even on an overflow retry.
            let intercept = row.backup(Continuation::new(R::zero()))?;
            edges.push(Backup {
                reward: finite(intercept.high)?,
                discount: 1.,
            });
            edges.push(Backup {
                reward: intercept.low,
                discount: p.discount,
            });
            if row.cut {
                break;
            }
            continue;
        }
        let base = if p.ratio == 1. { R::zero() } else { p.value };
        edges.push(Backup {
            reward: base,
            discount: p.ratio,
        });
        if p.ratio == 0. {
            break;
        }
        edges.push(Backup {
            reward: base.scaled(-1.),
            discount: 1.,
        });
        if !row.cost.is_zero() {
            let (unit, twice) = row.cost.term::<R>().map_err(|_| Error::InvalidCost)?;
            let charge = Backup {
                reward: unit,
                discount: 1.,
            };
            edges.push(charge);
            if twice {
                edges.push(charge);
            }
        }
        edges.push(Backup {
            reward: row.step.reward,
            discount: if p.discount == 0. {
                0.
            } else {
                row.step.discount
            },
        });
        if row.cut {
            break;
        }
    }
    let target = Continuation::recover_root(leaf, edges.iter().copied())?;
    let advantage = if training {
        let shift = Backup {
            reward: value.scaled(-1.),
            discount: 1.,
        };
        Continuation::recover_root(leaf, std::iter::once(shift).chain(edges.iter().copied()))?
    } else {
        R::zero()
    };
    Ok(Advantage { target, advantage })
}
