//! Estimate the difference of two means. The penultimate list estimates the posterior.
//! Conditional on everything so far, the last one estimates the prior.
//! Average their product over hidden boundaries before subtracting any scores.

use super::Plan;
#[path = "edges.rs"]
mod edges;
use edges::Cut;

#[cfg(test)]
#[path = "improvement_tests.rs"]
mod tests;

#[derive(Clone, Copy, Default)]
struct Moments {
    mass: f64,
    x: f64,
    q: f64,
    xq: f64,
}

impl Moments {
    fn point(x: f64, q: f64) -> Self {
        Self {
            mass: 1.,
            x,
            q,
            xq: x * q,
        }
    }

    fn add(self, weight: f64, right: Self) -> Self {
        Self {
            mass: self.mass + weight * right.mass,
            x: self.x + weight * right.x,
            q: self.q + weight * right.q,
            xq: self.xq + weight * right.xq,
        }
    }

    // Sum (x_i − x_j)(q_i − q_j) with the product weights.
    fn difference(self, right: Self) -> f64 {
        (self.xq * right.mass - self.x * right.q) + (self.mass * right.xq - self.q * right.x)
    }
}

#[derive(Clone, Copy, Default)]
struct Group {
    prefix: Moments,
    continuing: Moments,
    closed: Moments,
}

impl Group {
    #[inline]
    fn close(&mut self, cut: Cut<'_>, same: bool) {
        let row = cut.row;
        self.continuing = self.continuing.add(cut.release, self.prefix);
        if same {
            self.prefix = self.prefix.add(row.p, row.point);
            self.continuing = self.continuing.add(cut.direct, row.point);
        }
        self.closed = self.continuing.add(cut.known, self.prefix);
        if same {
            self.closed = self.closed.add(cut.terminal, row.point);
        }
    }
}

struct Reply {
    weight: u64,
    score: f64,
    count: u64,
    p: f64,
    mass: f64,
    inverse: f64,
    extra: f64,
    take: f64,
    pass: f64,
    point: Moments,
    bit: u64,
}

struct Stages {
    replies: Vec<Reply>,
    high: f64,
    range: f64,
    score_scale: f64,
    scale: f64,
    total: u64,
    stop: f64,
    more: f64,
    end: f64,
    groups: u64,
}

impl Stages {
    fn new(plan: &Plan, m: &[u64], scores: &[f64]) -> Option<Self> {
        let high = plan.high as f64;
        let width = (plan.high - plan.low) as f64;
        let scale = 1. / plan.total as f64;
        let stop = plan.low as f64 / high;
        let paid: u64 = plan.prior.iter().sum();
        let end = ((plan.total - paid) as f64 + stop * paid as f64) * scale;
        let mut groups = 0;
        let base = *m.iter().min()?;
        let origin = *scores.first()?;
        let lo = scores.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        // Rare order weights can be tiny before normalization. Keep small scores in the normal range.
        let score_scale = if hi - lo < 2f64.powi(-256) {
            2f64.powi(512)
        } else {
            1.
        };
        let replies = plan
            .prior
            .iter()
            .zip(m)
            .zip(scores)
            .map(|((&count, &weight), &q)| {
                // Bin boundaries are fixed before any replies. Only the occupied bins cost work.
                let bit = 1_u64 << (plan.high / weight).ilog2();
                groups |= bit;
                let p = count as f64 * scale;
                let above = (weight - plan.low) as f64;
                Reply {
                    weight,
                    score: q * score_scale,
                    count,
                    p,
                    mass: p * (weight as f64 / high),
                    inverse: high / weight as f64,
                    extra: p * (above / high),
                    take: (above / width) * (high / weight as f64),
                    pass: (plan.high - weight) as f64 / width,
                    point: Moments::point(
                        (weight - base) as f64 / high,
                        (q - origin) * score_scale,
                    ),
                    bit,
                }
            })
            .collect();
        Some(Self {
            score_scale,
            high,
            range: hi - lo,
            replies,
            scale,
            total: plan.total,
            stop,
            more: width / high,
            end,
            groups,
        })
    }

    fn order<'a>(
        &self,
        list: impl Iterator<Item = &'a usize> + Clone,
        seen: &mut [u8],
        epoch: u8,
        bins: &mut [Group],
    ) -> Option<f64> {
        let mut cuts = Vec::new();
        let fast = if bins.len() == 1 {
            self.reduce::<false, true>(list.clone(), seen, epoch, bins, &mut cuts)?
        } else {
            self.reduce::<false, false>(list.clone(), seen, epoch, bins, &mut cuts)?
        };
        let limit = self.more
            * (self.range * self.score_scale)
            * (self.replies.len() as f64)
            * (64. * f64::EPSILON);
        if fast.abs() > limit {
            return Some(fast);
        }
        // Revisit the same order only when subtraction could conceal the gain.
        self.reduce::<true, false>(list, seen, epoch | 128, bins, &mut cuts)
    }

    fn reduce<'a, 'b, const PAIRS: bool, const SINGLE: bool>(
        &'b self,
        list: impl Iterator<Item = &'a usize>,
        seen: &mut [u8],
        epoch: u8,
        bins: &mut [Group],
        cuts: &mut Vec<Cut<'b>>,
    ) -> Option<f64> {
        if !SINGLE && !PAIRS {
            bins.fill(Group::default());
        }
        let mut missing = self.replies.len();
        let (mut count, mut g, mut weight, mut extra, mut scale) = (0, 1., 0., 0., 0.);
        let mut single = Group::default();
        let (mut one, mut two, mut pilots, mut carry) = (0., 0., 0., 0.);
        let (mut result, mut norm) = (0., 0.);
        for &i in list {
            let stamp = seen.get_mut(i)?;
            if *stamp == epoch {
                continue;
            }
            *stamp = epoch;
            missing -= 1;
            let row = self.replies.get(i)?;
            // Every possible pilot has now reached this prefix. Keep the posterior mass divided by x.
            let arrival = (carry + two) / (g + extra);
            let release = arrival * scale;
            let direct = arrival * g * row.take;
            carry = arrival * g * row.pass;

            count += row.count;
            extra += row.extra;
            weight += row.mass;
            g = ((self.total - count) as f64 + self.stop * count as f64) * self.scale;
            let repeat = self.more * (count as f64 * self.scale);
            let ratio = self.end / g;
            // Scaled boundary masses for one, two and three lists. A last list with no new label gets the repeat factor.
            pilots += two;
            two = ratio * (one + repeat * ratio);
            one += ratio;
            norm += ratio * (pilots + repeat * two) * if missing == 0 { repeat } else { 1. };
            let reciprocal = 1. / weight;
            let known = (carry + two) * repeat * reciprocal;
            scale = extra * reciprocal;
            let terminal = carry * g * row.inverse;
            let cut = Cut {
                row,
                release,
                direct,
                known,
                terminal,
                ratio,
            };
            if PAIRS {
                cuts.push(cut);
            } else if SINGLE {
                result += 0.5 * self.end * single.closed.difference(row.point);
                single.close(cut, true);
                result += 0.5 * ratio * self.more * single.closed.difference(single.prefix);
            }
            if PAIRS || SINGLE {
                if missing == 0 {
                    break;
                }
                continue;
            }
            let mut lower = Moments::default();
            let mut active = self.groups;
            let mut pairs = 0.;
            for group in &mut *bins {
                let bit = 1_u64 << (63 - active.leading_zeros());
                active ^= bit;
                // New last-list labels are paired with the preceding boundary.
                if bit <= row.bit {
                    result += self.end
                        * if bit == row.bit { 0.5 } else { 1. }
                        * group.closed.difference(row.point);
                }
                group.close(cut, bit == row.bit);
                // Prior labels already in this prefix. Keep both directions in a bin and only high-to-low across bins.
                pairs += group.closed.difference(lower.add(0.5, group.prefix));
                lower = lower.add(1., group.prefix);
            }
            result += ratio * self.more * pairs;
            if missing == 0 {
                break;
            }
        }
        if PAIRS {
            result = edges::explicit(cuts, self.end, self.more, self.high)?;
        }
        (missing == 0 && norm > 0.).then_some(result / norm)
    }

    fn average(&self, lists: &[Vec<usize>], offsets: &[usize]) -> Option<f64> {
        let mut bins = vec![Group::default(); self.groups.count_ones() as usize];
        let mut seen = vec![0; self.replies.len()];
        let mut sum = 0.;
        for &k in offsets {
            let (a, b) = lists.split_at_checked(k)?;
            let order = b.iter().chain(a).flatten();
            sum += self.order(order.clone(), &mut seen, 2 * k as u8 + 1, &mut bins)?;
            sum += self.order(order.rev(), &mut seen, 2 * k as u8 + 2, &mut bins)?;
        }
        Some(sum / (2 * offsets.len()) as f64 / self.score_scale)
    }
}

impl Plan {
    /// Estimate the change from the prior to the scored posterior using only paid replies.
    /// Read all four lists in both directions. This consumes no randomness and preserves the posterior samples.
    /// The fast path takes linear time for fixed-width integers. Near cancellation, a second pass can take quadratic time
    /// in the number of paid labels. The gain is unbiased in exact arithmetic. Near zero, rounding can hide or reverse the sign.
    pub fn improvement(&self, m: &[u64], scores: &[f64]) -> Result<f64, &'static str> {
        self.improvement_on(m, scores, &[0])
    }

    // Extra cyclic offsets serve as a control in the comparison harness.
    pub(crate) fn improvement_on(
        &self,
        m: &[u64],
        scores: &[f64],
        offsets: &[usize],
    ) -> Result<f64, &'static str> {
        self.check_replies(m, scores)?;
        if offsets.is_empty()
            || !offsets
                .iter()
                .enumerate()
                .all(|(i, &k)| k < 4 && offsets.get(..i).is_some_and(|v| !v.contains(&k)))
        {
            return Err("expected distinct list offsets");
        }
        let study = Stages::new(self, m, scores).ok_or("empty replies")?;
        if study.range == 0. || m.iter().all(|x| Some(x) == m.first()) {
            return Ok(0.);
        }
        let result = study
            .average(&self.rows, offsets)
            .ok_or("invalid discovery order")?;
        let bound = study.more * study.range;
        if !result.is_finite() || result.abs() > bound + 1e-11 {
            return Err("invalid gain");
        }
        Ok(result.clamp(-bound, bound))
    }
}
