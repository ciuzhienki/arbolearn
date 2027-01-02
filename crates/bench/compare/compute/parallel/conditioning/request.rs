//! Experimental adapter for an existing four-draw request.
//! Keep the original sampler and return both estimates for comparison.

#[path = "../gradients/bounded/packet.rs"]
mod packet;
mod project;

pub use packet::{Output, Reply};
pub use project::{Method, Packet};

pub struct Request<'a> {
    plan: packet::Plan<'a>,
    prior: &'a [u64],
    low: u64,
    high: u64,
}

impl<'a> Request<'a> {
    /// Use fresh independent uniform words. Never cap list length.
    pub fn draw(
        prior: &'a [u64],
        low: u64,
        high: u64,
        next: &mut impl FnMut() -> u64,
    ) -> Result<Self, &'static str> {
        Ok(Self {
            plan: packet::Plan::draw(prior, low, high, 4, next)?,
            prior,
            low,
            high,
        })
    }

    /// Evaluate the fixed successor model once per index, in this order.
    pub fn needs(&self) -> &[usize] {
        self.plan.needs()
    }

    /// Deliver the four scored actions, original anchor, and discovery estimate.
    /// This comparison adapter includes both readouts and compression.
    pub fn finish(
        self,
        replies: &[Reply],
        next: &mut impl FnMut() -> u64,
    ) -> Result<(Output, f64), &'static str> {
        let paid = self.needs();
        if replies.len() != paid.len() || replies.iter().zip(paid).any(|(r, i)| r.action != *i) {
            return Err("wrong reply count or order");
        }
        let mut slots = vec![0; self.prior.len()];
        for (slot, &label) in paid.iter().enumerate() {
            slots[label] = slot;
        }
        let p = Packet {
            total: self.prior.iter().sum(),
            low: self.low,
            high: self.high,
            prior: paid.iter().map(|&i| self.prior[i]).collect(),
            multiplier: replies.iter().map(|r| r.multiplier).collect(),
            score: replies.iter().map(|r| r.score).collect(),
            lists: std::array::from_fn(|j| {
                self.plan.lists()[j].iter().map(|&i| slots[i]).collect()
            }),
        };
        p.check()?;
        let original = self.plan.finish(replies, next)?;
        Ok((original, p.estimate(Method::Rotations)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(seed: &mut u64) -> u64 {
        *seed ^= *seed >> 12;
        *seed ^= *seed << 25;
        *seed ^= *seed >> 27;
        seed.wrapping_mul(2685821657736338717)
    }

    #[test]
    fn same_queries_actions_and_random_stream() {
        let prior = [2, 1, 3, 8, 21, 1, 17];
        for start in 1..=512 {
            let (mut a, mut b) = (start, start);
            let original = packet::Plan::draw(&prior, 2, 9, 4, &mut || word(&mut a)).unwrap();
            let request = Request::draw(&prior, 2, 9, &mut || word(&mut b)).unwrap();
            assert_eq!(original.needs(), request.needs());
            let replies: Vec<_> = request
                .needs()
                .iter()
                .map(|&action| Reply {
                    action,
                    multiplier: [9, 2, 5, 8, 4, 3, 9][action],
                    score: [-0.5, 0.1, 0.7, 1., -1., -0.4, 0.][action],
                })
                .collect();
            let expected = original.finish(&replies, &mut || word(&mut a)).unwrap();
            let (actual, extra) = request.finish(&replies, &mut || word(&mut b)).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(a, b);
            assert!(extra.abs() <= 1. + 1e-14);
        }
    }

    #[test]
    fn reject_invalid_reply_before_acceptance() {
        for score in [f64::NAN, 1.01, -1.01] {
            let mut seed = 77;
            let req = Request::draw(&[1], 1, 2, &mut || word(&mut seed)).unwrap();
            let reply = Reply {
                action: 0,
                multiplier: 1,
                score,
            };
            assert!(
                req.finish(&[reply], &mut || panic!("consumed word"))
                    .is_err()
            );
        }
    }
}
