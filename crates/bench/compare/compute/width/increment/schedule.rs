//! Place new pairs using only forecasts and the two already observed scores.
use super::{Result, Table, choose};
use std::cmp::Reverse;

pub const SCALE: i32 = 374;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Rule {
    Keep,
    Fixed([usize; 8]),
    FixedStop([usize; 8]),
    Count([usize; 8]),
    Room,
    Gain,
    Stop,
}

impl Rule {
    pub fn parse(name: &str, pattern: &str, budget: usize) -> Result<Self> {
        if !matches!(budget, 16 | 32) {
            return Err("invalid budget".into());
        }
        let result = match (name, pattern) {
            ("keep", "-") => Self::Keep,
            ("room", "-") => Self::Room,
            ("gain", "-") => Self::Gain,
            ("stop", "-") => Self::Stop,
            ("fixed" | "spread" | "shape" | "fixed-stop" | "count", value) => {
                let digits: [u8; 8] = value.as_bytes().try_into()?;
                if !digits.iter().all(|d| (b'0'..=b'4').contains(d)) {
                    return Err("invalid fixed entry".into());
                }
                let counts = digits.map(|v| usize::from(v - b'0'));
                if counts.iter().sum::<usize>() != budget / 4
                    || counts.windows(2).any(|w| w[0] < w[1])
                    || (name == "spread" && counts[0] > 1)
                {
                    return Err("invalid fixed shape".into());
                }
                match name {
                    "fixed-stop" => Self::FixedStop(counts),
                    "count" => Self::Count(counts),
                    _ => Self::Fixed(counts),
                }
            }
            _ => return Err("invalid method".into()),
        };
        Ok(result)
    }
}

pub struct Evidence {
    pub n: usize,
    pub level: usize,
    pub chosen: u8,
    pub best: u8,
    pub next: [u8; 8],
}

pub type Distribution = Vec<Vec<f64>>;

// Entry [k][s] gives the probability of scoring strictly below s.
pub fn predictive(n: usize) -> Distribution {
    (0..=n)
        .map(|k| {
            let mut total = 0;
            (0..=n + 16)
                .map(|s| {
                    if s > k && s <= k + 17 {
                        let h = s - 1 - k;
                        total += choose(k + h, h) * choose(n - k + 16 - h, 16 - h);
                    }
                    total as f64 / choose(n + 17, 16) as f64
                })
                .collect()
        })
        .collect()
}

// Reserve zero for impossible changes, even if the rounded gain vanishes.
fn attainable(delta: f64, n: usize) -> i32 {
    1 + (9_000_000. * delta / (n + 18) as f64).round() as i32
}

fn prices(x: &Evidence, risk: &Table, cdf: &Distribution) -> [i32; 4] {
    let risk = &risk[usize::from(x.chosen)];
    let threshold = (usize::from(x.best) + 1..risk.len()).find(|&s| risk[s] <= 500);
    let Some(first) = threshold else {
        return [0; 4];
    };
    let mut earlier = [1.; 33];
    std::array::from_fn(|j| {
        let left = usize::from(x.next[2 * j]);
        let right = usize::from(x.next[2 * j + 1]);
        let top = left + 16;
        if first > top {
            return 0;
        }
        let mut delta = 0.;
        for s in first..=top {
            let below = cdf[left][s] * cdf[right][s];
            let weight = if s == first {
                (s - usize::from(x.chosen)) as f64
            } else {
                1.
            };
            delta += weight * earlier[s] * (1. - below);
            earlier[s] *= below;
        }
        attainable(delta, x.n)
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
pub struct Plan {
    pub pairs: [usize; 8],
    pub priority: [[i32; 4]; 8],
}

pub fn assign(
    rule: Rule,
    budget: usize,
    rows: &[Evidence; 8],
    risk: &[Table],
    cdf: &[Distribution],
) -> Plan {
    let mut plan = Plan::default();
    plan.priority = match rule {
        Rule::Keep => return plan,
        Rule::Fixed(pairs) => return Plan { pairs, ..plan },
        Rule::Count(pairs) => {
            let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
            order.sort_by_key(|&i| rows[i].n);
            for (i, k) in order.into_iter().zip(pairs) {
                plan.pairs[i] = k;
            }
            return plan;
        }
        Rule::FixedStop(pairs) => {
            plan.pairs = std::array::from_fn(|i| {
                let x = &rows[i];
                (0..pairs[i])
                    .take_while(|&j| {
                        let top = x.next[2 * j] + 16;
                        top > x.best
                            && risk[x.level][usize::from(x.chosen)][usize::from(top)] <= 500
                    })
                    .count()
            });
            return plan;
        }
        Rule::Room => rows.each_ref().map(|x| {
            std::array::from_fn(|j| {
                (i32::from(x.next[2 * j]) + 16 - i32::from(x.chosen)) * (SCALE / (x.n as i32 + 18))
            })
        }),
        Rule::Gain | Rule::Stop => rows
            .each_ref()
            .map(|x| prices(x, &risk[x.level], &cdf[x.level])),
    };
    for _ in 0..budget / 4 {
        let Some((value, _, Reverse(i))) = plan
            .pairs
            .iter()
            .enumerate()
            .filter(|&(_, &count)| count < 4)
            .map(|(i, &count)| (plan.priority[i][count], Reverse(count), Reverse(i)))
            .max()
        else {
            unreachable!()
        };
        if rule == Rule::Stop && value == 0 {
            break;
        }
        plan.pairs[i] += 1;
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unattainable_and_attainable_ties() {
        let risks = vec![super::super::table(20)];
        let cdf = vec![predictive(4)];
        let mut rows = std::array::from_fn(|_| Evidence {
            n: 4,
            level: 0,
            chosen: 20,
            best: 20,
            next: [4; 8],
        });
        assert_eq!(assign(Rule::Stop, 32, &rows, &risks, &cdf).pairs, [0; 8]);
        rows[0].chosen = 5;
        // Even a perfect later payment only ties the rejected offer.
        assert_eq!(assign(Rule::Stop, 32, &rows, &risks, &cdf).pairs, [0; 8]);
        rows[0].best = 6;
        let stop = assign(Rule::Stop, 32, &rows, &risks, &cdf);
        assert_eq!(stop.pairs, [4, 0, 0, 0, 0, 0, 0, 0]);
        assert!(stop.priority[0].windows(2).all(|x| x[0] >= x[1]));
        assert_eq!(
            assign(Rule::Gain, 32, &rows, &risks, &cdf).pairs,
            [4, 1, 1, 1, 1, 0, 0, 0]
        );
    }

    #[test]
    fn half_units_round_up_and_tiny_possible_changes_still_count() {
        assert_eq!(attainable(11. / 64., 4), 70_314);
        assert_eq!(attainable(17. / 64., 16), 70_314);
        assert_eq!(attainable(1e-16, 4), 1);
    }

    #[test]
    fn refuse_overdraft_and_wrong_shape() {
        assert!(Rule::parse("fixed", "44000000", 16).is_err());
        assert!(Rule::parse("fixed", "51000000", 16).is_err());
        assert!(Rule::parse("room", "11110000", 16).is_err());
        assert!(Rule::parse("spread", "22000000", 16).is_err());
    }
}
