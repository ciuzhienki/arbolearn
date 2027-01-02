// The hypothetical fall is a pricing stress test. The paid row never changes.

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    Skip,
    Local,
    Flip,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Meter {
    pub updates: usize,
    pub tests: usize,
    pub changes: usize,
    pub assignments: usize,
}

struct Recheck<'a> {
    rule: Rule,
    continuation: &'a [f64],
    weights: &'a [f64],
    p: usize,
    scores: Vec<f64>,
    meter: Meter,
}

impl<'a> Recheck<'a> {
    fn new(rule: Rule, p: usize, continuation: &'a [f64], weights: &'a [f64]) -> Self {
        Self {
            rule,
            continuation,
            weights,
            p,
            scores: vec![0.; weights.len()],
            meter: Meter::default(),
        }
    }

    fn refresh(&mut self, s: usize, rows: &[Row]) {
        self.meter.updates += 1;
        let span = s * self.p..(s + 1) * self.p;
        let menu = &rows[span.clone()];
        self.scores[span.clone()].fill(0.);
        let weight = self.weights[span].iter().copied().fold(0., f64::max);
        if weight == 0. {
            return;
        }
        let Some(event) = menu.iter().find_map(|r| r.last_fall) else {
            return;
        };
        let mut values = [f64::INFINITY; 4];
        for (q, r) in values.iter_mut().zip(menu) {
            let mut anchor = r.clone();
            anchor_wait(&mut anchor, s);
            *q = anchor.value(self.continuation, usize::MAX);
        }
        let choice = best(&values);
        let row = &menu[choice];
        let t = row.next.len();
        if t == 8 {
            return;
        }
        if self.rule == Rule::Flip {
            let mut alt = row.clone();
            alt.add(event);
            values[choice] = f64::INFINITY;
            self.meter.tests += 1;
            if alt.value(self.continuation, usize::MAX) <= values[best(&values)] {
                return;
            }
            self.meter.changes += 1;
        }
        self.scores[s * self.p + choice] = weight / (1 + t) as f64;
    }

    fn update(&mut self, rows: &[Row], trace: &[u8], start: usize) {
        if self.rule == Rule::Skip || trace.len() < start {
            return;
        }
        if trace.len() == start {
            for s in 0..rows.len() / self.p {
                self.refresh(s, rows);
            }
        } else {
            self.refresh(usize::from(*trace.last().unwrap()) / self.p, rows);
        }
    }
}

#[cfg(test)]
#[path = "tests/sensitivity.rs"]
mod sensitivity;
