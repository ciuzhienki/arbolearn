//! The controllers see two fitted forecasts and the history of their own search.

use super::tasks::{Input, standardize};
use arbolearn::search::{Config, Interior, Noise, RootPolicy, Spec};
use std::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Rule {
    Tracking,
    Regularized,
    Uct04,
    Uct14,
    Puct04,
    Puct125,
}

impl Rule {
    pub fn name(self) -> &'static str {
        match self {
            Self::Tracking => "track",
            Self::Regularized => "reg",
            Self::Uct04 => "uct04",
            Self::Uct14 => "uct14",
            Self::Puct04 => "puct04",
            Self::Puct125 => "puct125",
        }
    }

    fn interior(self) -> Interior {
        match self {
            Self::Tracking => Interior::Tracking,
            Self::Regularized => Interior::Regularized,
            Self::Uct04 => Interior::Uct { c: 0.4 },
            Self::Uct14 => Interior::Uct { c: 1.4 },
            Self::Puct04 | Self::Puct125 => Interior::Puct {
                c: if self == Self::Puct04 { 0.4 } else { 1.25 },
                fpu: 0.2,
                loss: None,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Method {
    Fixed(Rule, u32, u32, bool),
    Drawn,
    DrawnAdaptive,
    Adaptive,
    Entropy,
    Uncertain,
    Progressive,
    Depth,
    Allocation,
    Stop,
    Half,
    ThreeQuarters,
    Even,
    Split,
    Gain,
    Joint,
    Bounded,
}

impl fmt::Display for Method {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fixed(rule, k, h, mean) => write!(
                f,
                "{}{}-{k}-{h}",
                if *mean { "mean-" } else { "" },
                rule.name()
            ),
            Self::Drawn => write!(f, "drawn"),
            Self::DrawnAdaptive => write!(f, "drawn-adaptive"),
            Self::Adaptive => write!(f, "adaptive"),
            Self::Entropy => write!(f, "entropy"),
            Self::Uncertain => write!(f, "uncertain"),
            Self::Progressive => write!(f, "progressive"),
            Self::Depth => write!(f, "depth"),
            Self::Allocation => write!(f, "allocation"),
            Self::Stop => write!(f, "stop"),
            Self::Half => write!(f, "half"),
            Self::ThreeQuarters => write!(f, "three-quarters"),
            Self::Even => write!(f, "even"),
            Self::Split => write!(f, "split"),
            Self::Gain => write!(f, "gain"),
            Self::Joint => write!(f, "joint"),
            Self::Bounded => write!(f, "bounded"),
        }
    }
}

pub struct Plan {
    pub config: Config,
    pub spec: Spec<usize>,
    pub rule: Rule,
    pub horizon: u32,
}

impl Method {
    pub fn grid(width: usize) -> Vec<Self> {
        use Rule::*;
        let mut methods = vec![
            Self::Drawn,
            Self::DrawnAdaptive,
            Self::Adaptive,
            Self::Entropy,
            Self::Uncertain,
            Self::Progressive,
            Self::Depth,
            Self::Allocation,
            Self::Stop,
            Self::Half,
            Self::ThreeQuarters,
            Self::Even,
            Self::Split,
            Self::Gain,
            Self::Joint,
            Self::Bounded,
        ];
        let caps: &[u32] = if width == 4 {
            &[2, 16]
        } else {
            &[2, 4, 8, 16, 32]
        };
        for &k in caps {
            for rule in [Tracking, Regularized, Uct04, Uct14, Puct04, Puct125] {
                for h in [0, 2, 4, 8] {
                    for mean in [false, true] {
                        methods.push(Self::Fixed(rule, k, h, mean));
                    }
                }
            }
        }
        methods
    }

    pub fn pooled(self) -> bool {
        matches!(
            self,
            Self::Even | Self::Split | Self::Gain | Self::Joint | Self::Bounded
        )
    }

    pub fn joint(self) -> bool {
        matches!(self, Self::Joint | Self::Bounded)
    }

    pub fn scheduled(self, budget: u32) -> u32 {
        match self {
            Self::Half => budget / 2,
            Self::ThreeQuarters => 3 * budget / 4,
            _ if self.pooled() => 3 * budget / 2,
            _ => budget,
        }
    }

    pub fn plan(self, input: &Input, budget: u32) -> Plan {
        let scheduled = self.scheduled(budget);
        let mut spec = if matches!(self, Self::Adaptive | Self::DrawnAdaptive) {
            Spec::adaptive(scheduled)
        } else {
            Spec::halving(scheduled)
        };
        if !matches!(self, Self::Drawn | Self::DrawnAdaptive) {
            spec.noise = Noise::Zero;
        }
        let mut rule = Rule::Tracking;
        let mut horizon = 0;
        if let Self::Fixed(interior, k, h, _) = self {
            spec.root = RootPolicy::Halving { candidates: k };
            rule = interior;
            horizon = h;
        }
        if self == Self::Entropy {
            spec.root = RootPolicy::Halving {
                candidates: entropy_width(&input.q, &input.r),
            };
        }
        if self.joint() || matches!(self, Self::Uncertain | Self::Depth | Self::Allocation) {
            let eligible = overlap(&input.q, &input.r);
            let count = eligible.iter().filter(|&&x| x).count() as u32;
            let uncertain = count.max(2);
            let legal = input.q.len() as u32;
            let k = if self.joint() {
                (f64::from(uncertain * entropy_width(&input.q, &input.r))
                    .sqrt()
                    .ceil() as u32)
                    .max(uncertain)
                    .min(legal)
            } else if self == Self::Uncertain {
                uncertain
            } else {
                16.min(legal)
            };
            spec.root = RootPolicy::Halving { candidates: k };
            if self.joint() || self == Self::Uncertain {
                spec.exclude = exclusions(&input.q, &eligible, k);
            }
            if (self.joint() || self == Self::Allocation) && count > 1 {
                rule = Rule::Regularized;
            }
            if self == Self::Depth || self == Self::Bounded {
                horizon = if count == 1 {
                    2
                } else {
                    budget.div_ceil(k).clamp(4, 8)
                };
            }
        }
        Plan {
            config: Config {
                interior: rule.interior(),
                seed: input.seed,
                progressive_widening: self.joint() || self == Self::Progressive,
                ..Config::default()
            },
            spec,
            rule,
            horizon,
        }
    }
}

fn entropy_width(q: &[f64], r: &[f64]) -> u32 {
    let mut scores = standardize(q);
    scores.sort_by(|a, b| b.total_cmp(a));
    let gap = match scores.as_slice() {
        [a, b, ..] => a - b,
        _ => return scores.len() as u32,
    };
    let disagreement = q
        .iter()
        .zip(r)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max)
        .max(1e-9);
    let mut raw = q.to_vec();
    raw.sort_by(|a, b| b.total_cmp(a));
    let gap = match raw.as_slice() {
        [a, b, ..] => gap.min((a - b) / disagreement),
        _ => 0.,
    };
    let mass = scores.iter().map(|x| x.exp()).sum::<f64>();
    let entropy = scores
        .iter()
        .map(|x| {
            let p = x.exp() / mass;
            -p * p.ln()
        })
        .sum::<f64>();
    (entropy.exp() / (1. + gap))
        .ceil()
        .clamp(2., q.len() as f64) as u32
}

fn overlap(q: &[f64], r: &[f64]) -> Vec<bool> {
    let low = q.iter().chain(r).copied().fold(f64::INFINITY, f64::min);
    let high = q.iter().chain(r).copied().fold(f64::NEG_INFINITY, f64::max);
    let best = q
        .iter()
        .zip(r)
        .map(|(&x, &y)| x.min(y))
        .fold(f64::NEG_INFINITY, f64::max);
    let margin = ((high - low) / 4.).max(1e-9);
    q.iter()
        .zip(r)
        .map(|(&x, &y)| x.max(y) >= best - margin)
        .collect()
}

// All plausible actions survive. Add others by forecast only when the controller requests a wider menu.
fn exclusions(q: &[f64], eligible: &[bool], width: u32) -> Vec<usize> {
    let mut slots = q
        .iter()
        .zip(eligible)
        .enumerate()
        .filter_map(|(i, (&score, &keep))| (!keep).then_some((i, score)))
        .collect::<Vec<_>>();
    slots.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
    slots
        .into_iter()
        .take(q.len().saturating_sub(width as usize))
        .map(|(i, _)| i)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn width_responds_to_gaps_and_disagreement() {
        assert_eq!(entropy_width(&[0.; 8], &[0.; 8]), 8);
        let q = [5., 0., 0., 0., 0.];
        assert_eq!(entropy_width(&q, &q), 2);
        assert_eq!(
            overlap(&[1., 0., -1.], &[2., 0., -1.]),
            [true, false, false]
        );
        assert_eq!(overlap(&[0.; 8], &[0.; 8]), [true; 8]);
        let q = [3., 2., 1., 0.];
        let eligible = overlap(&q, &[3., 0., 0., 3.5]);
        assert_eq!(eligible, [true, false, false, true]);
        assert_eq!(exclusions(&q, &eligible, 2), [2, 1]);
    }
}
