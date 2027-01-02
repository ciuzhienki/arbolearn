//! Contract the fixed cubic kernel in 16 scalar or eight locally centered actions per interval.

use super::{Conditional, centered::Moment};

#[derive(Clone, Copy, Default)]
struct Terms {
    delta: f64,
    half_inverse: f64,
    short: f64,
    long: f64,
    step: f64,
    inverse: f64,
}

impl Conditional<'_> {
    pub fn separated(&self, local: bool) -> Vec<f64> {
        let n = self.scores.len();
        let mut out = vec![0.; n];
        let first = self.scores[0];
        if self.scores.iter().all(|r| r.offset(first) == 0.) {
            return out;
        }
        let mut anchor = [None; 128];
        for &r in self.scores {
            anchor[(64 + r.bucket()) as usize].get_or_insert(r);
        }
        let mut terms = vec![Terms::default(); n];
        let mut a = vec![0.; n];
        let mut b = vec![0.; n];
        let mut scratch = if local { Vec::new() } else { vec![(0., 0.); n] };
        let mut moments = if local {
            vec![(Moment::default(), Moment::default()); n]
        } else {
            Vec::new()
        };
        for &origin in anchor.iter().flatten() {
            let bucket = origin.bucket();
            let h = f64::from_bits(((1023 + bucket) as u64) << 52);
            for (item, &score) in terms.iter_mut().zip(self.scores) {
                let r = score.teacher as f64 / score.student as f64 / h;
                let inverse = (1.5 + r).recip();
                let (short, long) = match score.bucket().cmp(&bucket) {
                    std::cmp::Ordering::Less => (0., 0.),
                    std::cmp::Ordering::Equal => (1., 0.5 * inverse),
                    std::cmp::Ordering::Greater => (0., inverse),
                };
                *item = Terms {
                    delta: score.offset(origin) / h,
                    half_inverse: 0.5 / r,
                    short,
                    long,
                    step: 1.5 - r,
                    inverse,
                };
            }
            for power in 0..4 {
                for swap in [false, true] {
                    let passes = if local { 1 } else { 2 };
                    for pass in 0..passes {
                        for (k, t) in terms.iter().enumerate() {
                            (a[k], b[k]) = if swap {
                                (t.long, t.short)
                            } else {
                                (t.short, t.long)
                            };
                            if power == 3 {
                                b[k] *= t.half_inverse;
                            }
                            if local {
                                continue;
                            }
                            if pass == 1 {
                                a[k] *= -t.delta;
                            } else {
                                b[k] *= t.delta;
                            }
                        }
                        if local {
                            self.centered_term(&a, &b, h, &mut out, &mut moments);
                        } else {
                            self.add(&a, &b, &mut out, &mut scratch);
                        }
                    }
                }
                if power < 3 {
                    for t in &mut terms {
                        t.short *= t.step;
                        if power < 2 {
                            t.long *= t.inverse;
                        }
                    }
                }
            }
        }
        out
    }
}
