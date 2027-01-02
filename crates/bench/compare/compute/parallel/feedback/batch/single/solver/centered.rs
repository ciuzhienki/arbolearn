//! Track the first moment about a local ratio. Query both directions in one pass.

use super::{Conditional, Scores};

#[derive(Clone, Copy, Default)]
pub(super) struct Moment {
    anchor: usize,
    bound: f64,
    mass: f64,
    shift: f64,
}

impl Moment {
    fn point(anchor: usize, mass: f64) -> Self {
        Self {
            anchor,
            bound: mass.abs(),
            mass,
            shift: 0.,
        }
    }

    fn scale(self, w: f64) -> Self {
        Self {
            anchor: self.anchor,
            bound: w.abs() * self.bound,
            mass: self.mass * w,
            shift: self.shift * w,
        }
    }

    fn at(self, k: usize, scores: &[Scores]) -> f64 {
        self.shift + self.mass * scores[self.anchor].offset(scores[k])
    }

    fn plus(self, other: Self, scores: &[Scores]) -> Self {
        let (a, b) = if self.bound >= other.bound {
            (self, other)
        } else {
            (other, self)
        };
        if b.bound == 0. {
            return a;
        }
        Self {
            anchor: a.anchor,
            bound: a.bound + b.bound,
            mass: a.mass + b.mass,
            shift: a.shift + b.at(a.anchor, scores),
        }
    }
}

impl Conditional<'_> {
    pub(super) fn centered_term(
        &self,
        a: &[f64],
        b: &[f64],
        h: f64,
        out: &mut [f64],
        scratch: &mut [(Moment, Moment)],
    ) {
        let scores = self.scores;
        let mut prefix = Moment::default();
        let mut first = Moment::default();
        let mut carry = Moment::default();
        for (k, r) in self.slots.iter().enumerate() {
            prefix = prefix.plus(Moment::point(k, r.mass * a[k]), scores);
            first = first.plus(Moment::point(k, r.paid * b[k]), scores);
            let mut here = Moment::point(k, r.visible * a[k]).plus(prefix.scale(r.hidden), scores);
            if k != 0 {
                out[k] += b[k] * r.accept * carry.at(k, scores) / h;
                here = here.plus(carry.scale(r.reject), scores);
            }
            let u = here.scale(1. / r.dx);
            scratch[k] = (first, u);
            carry = u.scale(r.gap);
        }
        out[0] += b[0] * carry.at(0, scores) / h;
        let mut tail = Moment::point(0, b[0]);
        let mut saved = Moment::default();
        let mut total = Moment::default();
        for (k, r) in self.slots.iter().enumerate().rev() {
            let (initial, u) = scratch[k];
            let value = tail.scale(r.gap).plus(initial, scores).scale(1. / r.dx);
            saved = saved.plus(value.scale(r.hidden), scores);
            total = total.plus(u, scores);
            let row = r.visible * value.at(k, scores) + r.mass * saved.at(k, scores);
            let col = r.paid * total.at(k, scores);
            out[k] += (a[k] * row + b[k] * col) / h;
            tail = value
                .scale(r.reject)
                .plus(Moment::point(k, r.accept * b[k]), scores);
        }
    }
}
