//! Reuse path segments across consecutive starts, including overlapping training windows.

use super::{
    Backup, Blocks, Error, Forecast, LeafDiscounts, Prefix, ReturnPlan, Transition, Utility, check,
    discount, finite, one_step, policy_mean,
};
use crate::rl::returns::{Continuation, lambda_returns};

// Ordinary rows have no adjustment (N = 0). A teacher adds one pair
// ((V, c), Q). Only subtract Q when actually following the next action.
#[derive(Clone, Copy)]
pub(super) struct Decision<R, const N: usize> {
    pub step: Backup<R>,
    pub branch: [(Backup<R>, R); N],
    pub cut: bool,
}

fn center<R: Utility>(q: R) -> Backup<R> {
    Backup {
        reward: q.scaled(-1.),
        discount: 1.,
    }
}

#[derive(Clone, Copy)]
struct Block<R, const N: usize> {
    path: Prefix<R>,
    pending: [R; N],
    leaf: R,
}

impl<R: Utility, const N: usize> Block<R, N> {
    fn new(row: Decision<R, N>, leaf: R) -> Self {
        let mut path = Prefix::new().append(row.step);
        let pending = row.branch.map(|(target, q)| {
            path = path.append(target);
            q
        });
        Self {
            path,
            pending,
            leaf,
        }
    }

    fn then(self, next: Self) -> Self {
        let mut path = self.path;
        for q in self.pending {
            path = path.append(center(q));
        }
        Self {
            path: path.then(next.path),
            pending: next.pending,
            leaf: next.leaf,
        }
    }
}

// A block's intermediate rewards can overflow while its requested
// target fits. Retry the affected path in reverse using its saved leaf.
#[cold]
fn recover<T, R: Utility, const N: usize>(
    rows: &[T],
    start: usize,
    depth: usize,
    parts: impl Fn(&T) -> Decision<R, N>,
    leaf: R,
) -> Result<R, Error> {
    let decisions = rows.iter().skip(start).take(depth).map(&parts);
    let mut scan = decisions.clone();
    let count = scan
        .position(|row| {
            // As in Prefix, a product of live coefficients can round to zero.
            row.cut || row.step.discount == 0. || row.branch.iter().any(|(e, _)| e.discount == 0.)
        })
        .map_or(decisions.len(), |i| i + 1);
    let edges = decisions.take(count).enumerate().flat_map(|(i, row)| {
        let follow = i + 1 < count;
        let branch = row
            .branch
            .into_iter()
            .flat_map(move |(target, q)| std::iter::once(target).chain(follow.then(|| center(q))));
        std::iter::once(row.step).chain(branch)
    });
    Continuation::recover_root(leaf, edges)
}

// Doubling needs a suffix one whole block away. At the highest level,
// or once the block already covers the input, only the lower bits of an
// irregular final depth can request an earlier suffix from this queue.
pub(super) fn queued(width: usize, last: usize, rows: usize) -> usize {
    if width < rows && width <= last / 2 {
        return width;
    }
    let skip = last & (width - 1);
    if last & width != 0 && skip < rows {
        skip
    } else {
        0
    }
}

impl ReturnPlan {
    /// Apply a frozen plan to every start in one chronological stream, before shuffling. A time limit bootstraps from the final observation. Neither a reset nor a zero discount can be crossed.
    ///
    /// Compared with calling [`Self::forecast`] on each suffix, this shares a single estimate per needed successor. Supply a fixed predictor independent of call order. For `T` rows and maximum supported depth `H`, ordinary work is `O(T log(H + 1))`. Intermediate overflow adds a scaled pass over the affected segment. Additional storage beyond the labels is `O(H)`. Grouping edges may change rounding.
    ///
    /// # Errors
    ///
    /// Rejects invalid discounts, non-finite rewards or estimates that affect a target, and overflow.
    pub fn targets<O, A, R: Utility, I>(
        &self,
        rows: &[Transition<O, A, R, I>],
        gamma: f64,
        mut value: impl FnMut(&O) -> R,
    ) -> Result<Vec<R>, Error> {
        let (first, last) = self.active();
        // If the shortest horizon reaches the end, all active candidates
        // stop at the same cut. Back up once without multiplying prefixes.
        if last == 1 || first >= rows.len() {
            return lambda_returns(rows, gamma, f64::from(last > 1), value);
        }
        discount(gamma)?;
        let mut result = Vec::with_capacity(rows.len());
        let mut run = 0;
        for (i, row) in rows.iter().enumerate() {
            let step = &row.next;
            check(step.raw_edge())?;
            run += 1;
            let live = step.backup(gamma).discount != 0.;
            let cut = step.end.done() || !live || i + 1 == rows.len();
            // A live successor used at any longer horizon is also reached by a later start at the shortest horizon.
            result.push(if live && (cut || run >= first) {
                finite(value(&step.observation))?
            } else {
                R::zero()
            });
            if cut {
                run = 0;
            }
        }

        self.combine(
            rows,
            &mut result,
            last,
            |row| Decision {
                step: row.next.backup(gamma),
                branch: [],
                cut: row.next.end.done(),
            },
            None,
        )?;
        Ok(result)
    }

    // Each row is one decision even when its action correction has several
    // additive parts. `labels` enters with each leaf and exits with its target.
    pub(super) fn combine<T, R: Utility, const N: usize>(
        &self,
        rows: &[T],
        labels: &mut [R],
        last: usize,
        parts: impl Fn(&T) -> Decision<R, N>,
        mut forecasts: Option<&mut Vec<Forecast<R>>>,
    ) -> Result<(), Error> {
        let mut blocks = Blocks::new(self, last, rows.len());
        let mut terms = Vec::with_capacity(self.weights.len());
        let mut discounts = LeafDiscounts::new();
        for (start, (row, label)) in rows.iter().zip(labels).enumerate().rev() {
            let row = parts(row);
            let block = Block::new(row, *label);
            let cut = row.cut || block.path.is_closed();
            terms.clear();
            blocks.push(block, cut, Block::then, |b, width, mass| {
                if mass > 0. || forecasts.is_some() {
                    let value = if width == 1 || cut || start + 1 == rows.len() {
                        // At a one-decision cutoff a teacher supplies V
                        // in the branch. No recorded Q has been followed.
                        let next = row
                            .branch
                            .iter()
                            .rev()
                            .fold(b.leaf, |v, (edge, _)| edge.apply(v));
                        one_step(row.step, next)?
                    } else {
                        finite(b.path.apply(b.leaf))
                            .or_else(|_| recover(rows, start, width, &parts, b.leaf))?
                    };
                    if forecasts.is_some() {
                        discounts.record(terms.len(), b.path.scaled_discount(1.))?;
                    }
                    terms.push((mass, value));
                }
                Ok::<_, Error>(())
            })?;
            *label = finite(policy_mean(terms.iter().copied()))?;
            if let Some(out) = &mut forecasts {
                out.push(self.snapshot(&terms, *label, &discounts));
            }
        }
        if let Some(out) = forecasts {
            out.reverse();
        }
        Ok(())
    }
}
