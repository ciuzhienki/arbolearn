//! Streaming parameter averages for a fixed number of checkpoints. Probes must retain the same state and legal action order throughout training.

use std::io::{self, Error, ErrorKind::InvalidData, Read, Write};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    Uniform,
    Ema(f64),
    Swa(usize),
    Stable,
    Confidence,
    Neutral,
    Surprise,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Average {
    rule: Rule,
    total: usize,
    seen: usize,
    mass: f64,
    model: Vec<f64>,
    menus: Vec<usize>,
    // Stability stores the last ordering per pair and the sum of change fractions.
    order: Vec<u8>,
    changes: f64,
    // Confidence stores a running mean and centered sum of squares for each pair.
    gaps: Vec<[f64; 2]>,
}

fn check(condition: bool) -> io::Result<()> {
    condition
        .then_some(())
        .ok_or_else(|| Error::new(InvalidData, "invalid average"))
}

// Restrict inputs to the range of single precision. Gap squares and moment updates then have ample headroom in double precision.
fn scores(values: &[f64]) -> bool {
    values.iter().all(|v| v.abs() <= f64::from(f32::MAX))
}

impl Average {
    pub fn new(rule: Rule, total: usize) -> Self {
        Self {
            rule,
            total,
            seen: 0,
            mass: 0.,
            model: Vec::new(),
            menus: Vec::new(),
            order: Vec::new(),
            changes: 0.,
            gaps: Vec::new(),
        }
    }

    pub fn weights(&self) -> Option<&[f64]> {
        (self.mass() > 0.).then_some(&self.model)
    }

    /// Effective mass after the last update. For a stable window, a return to one marks a reset.
    pub fn mass(&self) -> f64 {
        self.mass
    }

    /// Check external checkpoint metadata. The caller binds the ordered state and action identities to the training inputs.
    pub fn validate_for(
        &self,
        rule: Rule,
        total: usize,
        seen: usize,
        parameters: usize,
        menus: &[usize],
    ) -> io::Result<()> {
        self.settings()?;
        check((self.rule, self.total, self.seen) == (rule, total, seen))?;
        if seen > 0 {
            check(self.model.len() == parameters)?;
            if !self.menus.is_empty() {
                check(self.menus == menus)?;
            }
        }
        Ok(())
    }

    fn settings(&self) -> io::Result<()> {
        check(self.total > 0 && self.seen <= self.total)?;
        match self.rule {
            Rule::Ema(alpha) => check(alpha > 0. && alpha <= 1.),
            Rule::Swa(tail) => check(tail > 0 && tail <= self.total),
            _ => Ok(()),
        }
    }

    /// Return the incoming weight before normalization. The EMA uses its coefficient after the first read. Fixed rules ignore the probe.
    pub fn push(&mut self, model: &[f64], probe: &[Vec<f64>]) -> io::Result<f64> {
        let menus: Vec<_> = probe.iter().map(Vec::len).collect();
        self.validate_for(self.rule, self.total, self.seen, model.len(), &menus)?;
        check(self.seen < self.total && !model.is_empty() && scores(model))?;
        if matches!(
            self.rule,
            Rule::Stable | Rule::Confidence | Rule::Neutral | Rule::Surprise
        ) {
            check(
                probe.iter().any(|q| q.len() >= 2)
                    && probe.iter().all(|q| !q.is_empty() && scores(q)),
            )?;
            if self.seen == 0 {
                let pairs = pair_count(&menus)?;
                self.menus = menus;
                if self.rule == Rule::Stable {
                    self.order.resize(pairs, 0);
                } else {
                    self.gaps.resize(pairs, [0.; 2]);
                }
            }
        }
        let weight = match self.rule {
            Rule::Ema(alpha) if self.seen > 0 => {
                self.mass = 1. - alpha;
                alpha
            }
            Rule::Swa(tail) if self.seen < self.total - tail => 0.,
            Rule::Stable => {
                self.reset_if_unstable(probe);
                1.
            }
            Rule::Confidence | Rule::Neutral | Rule::Surprise => self.confidence(probe),
            _ => 1.,
        };
        if self.seen == 0 {
            self.model.resize(model.len(), 0.);
        }
        if weight > 0. {
            if self.mass == 0. {
                self.model.copy_from_slice(model);
            } else {
                let fraction = weight / (self.mass + weight);
                for (mean, value) in self.model.iter_mut().zip(model) {
                    *mean += fraction * (value - *mean);
                }
            }
            self.mass += weight;
        }
        self.seen += 1;
        Ok(weight)
    }

    fn reset_if_unstable(&mut self, probe: &[Vec<f64>]) {
        let mut last = self.order.iter_mut();
        let mut changed = 0;
        for q in probe {
            for (i, a) in q.iter().enumerate() {
                for b in &q[i + 1..] {
                    let slot = last.next().expect("one slot per pair");
                    let order = u8::from(a >= b);
                    changed += usize::from(order != *slot);
                    *slot = order;
                }
            }
        }
        if self.seen > 0 {
            let fraction = changed as f64 / self.order.len() as f64;
            if self.seen > 1 && fraction > self.changes / (self.seen - 1) as f64 {
                self.mass = 0.;
            }
            self.changes += fraction;
        }
    }

    fn confidence(&mut self, probe: &[Vec<f64>]) -> f64 {
        let mut history = self.gaps.iter_mut();
        let mut sum = 0.;
        let mut eligible = 0;
        for q in probe.iter().filter(|row| row.len() >= 2) {
            eligible += 1;
            let top = best(q, None);
            let second = best(q, Some(top));
            for (i, a) in q.iter().enumerate() {
                for (j, b) in q.iter().enumerate().skip(i + 1) {
                    let [mean, m2] = history.next().expect("one slot per pair");
                    let gap = a - b;
                    if self.seen >= 2 && i == top.min(second) && j == top.max(second) {
                        let shift = if self.rule == Rule::Surprise {
                            (gap - *mean).powi(2)
                        } else {
                            0.
                        };
                        let denominator = gap * gap + *m2 / (self.seen - 1) as f64 + shift;
                        if denominator > 0. {
                            sum += gap * gap / denominator;
                        }
                    }
                    let delta = gap - *mean;
                    *mean += delta / (self.seen + 1) as f64;
                    *m2 += delta * (gap - *mean);
                }
            }
        }
        if self.seen < 2 {
            if self.rule == Rule::Neutral { 0.5 } else { 1. }
        } else {
            sum / eligible as f64
        }
    }

    /// Store only persistent state. Bind a checkpoint to its training inputs and verify its digest before loading it.
    pub fn write(&self, out: &mut impl Write) -> io::Result<()> {
        self.settings()?;
        out.write_all(b"AVG\x01")?;
        let (kind, arg) = match self.rule {
            Rule::Uniform => (0, 0),
            Rule::Ema(alpha) => (1, alpha.to_bits()),
            Rule::Swa(tail) => (2, tail as u64),
            Rule::Stable => (3, 0),
            Rule::Confidence => (4, 0),
            Rule::Neutral => (5, 0),
            Rule::Surprise => (6, 0),
        };
        for x in [
            kind,
            arg,
            self.total as u64,
            self.seen as u64,
            self.mass.to_bits(),
            self.changes.to_bits(),
            self.model.len() as u64,
            self.menus.len() as u64,
        ] {
            out.write_all(&x.to_le_bytes())?;
        }
        for &size in &self.menus {
            out.write_all(&(size as u64).to_le_bytes())?;
        }
        for x in &self.model {
            out.write_all(&x.to_le_bytes())?;
        }
        out.write_all(&self.order)?;
        for x in self.gaps.as_flattened() {
            out.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn read(input: &mut impl Read) -> io::Result<Self> {
        let mut header = [0; 4];
        input.read_exact(&mut header)?;
        check(&header == b"AVG\x01")?;
        let rule = match (word(input)?, word(input)?) {
            (0, 0) => Rule::Uniform,
            (1, bits) => Rule::Ema(f64::from_bits(bits)),
            (2, tail) => Rule::Swa(size(tail)?),
            (3, 0) => Rule::Stable,
            (4, 0) => Rule::Confidence,
            (5, 0) => Rule::Neutral,
            (6, 0) => Rule::Surprise,
            _ => return Err(Error::new(InvalidData, "unknown average")),
        };
        let mut avg = Self::new(rule, size(word(input)?)?);
        avg.seen = size(word(input)?)?;
        avg.settings()?;
        avg.mass = f64::from_bits(word(input)?);
        avg.changes = f64::from_bits(word(input)?);
        check((0. ..=avg.seen as f64).contains(&avg.mass))?;
        check((0. ..=avg.seen.saturating_sub(1) as f64).contains(&avg.changes))?;
        check(rule == Rule::Stable || avg.changes == 0.)?;
        let warm = avg.seen.min(2) as f64;
        check(match rule {
            Rule::Uniform => avg.mass == avg.seen as f64,
            Rule::Ema(_) => avg.mass == f64::from(avg.seen > 0),
            Rule::Swa(tail) => avg.mass == avg.seen.saturating_sub(avg.total - tail) as f64,
            Rule::Stable if avg.seen <= 2 || avg.changes == 0. => avg.mass == avg.seen as f64,
            Rule::Stable => avg.mass >= 1. && avg.mass.fract() == 0.,
            Rule::Confidence | Rule::Surprise => avg.mass >= warm,
            Rule::Neutral => (warm * 0.5..=avg.seen as f64 - warm * 0.5).contains(&avg.mass),
        })?;
        let parameters = size(word(input)?)?;
        let states = size(word(input)?)?;
        check((parameters > 0) == (avg.seen > 0))?;
        check(
            (states > 0)
                == (avg.seen > 0
                    && matches!(
                        rule,
                        Rule::Stable | Rule::Confidence | Rule::Neutral | Rule::Surprise
                    )),
        )?;
        for _ in 0..states {
            avg.menus.push(size(word(input)?)?);
        }
        let pairs = pair_count(&avg.menus)?;
        check(states == 0 || pairs > 0)?;
        for _ in 0..parameters {
            let x = f64::from_bits(word(input)?);
            check(scores(&[x]))?;
            avg.model.push(x);
        }
        if rule == Rule::Stable {
            for _ in 0..pairs {
                let mut order = [0];
                input.read_exact(&mut order)?;
                check(order[0] <= 1)?;
                avg.order.push(order[0]);
            }
        } else if matches!(rule, Rule::Confidence | Rule::Neutral | Rule::Surprise) {
            for _ in 0..pairs {
                let mean = f64::from_bits(word(input)?);
                let m2 = f64::from_bits(word(input)?);
                let limit = f64::from(f32::MAX);
                check(mean.abs() <= 2. * limit)?;
                check(
                    (0. ..=(4. * limit).powi(2) * avg.seen.saturating_sub(1) as f64).contains(&m2),
                )?;
                avg.gaps.push([mean, m2]);
            }
        }
        Ok(avg)
    }
}

fn best(q: &[f64], skip: Option<usize>) -> usize {
    let first = usize::from(skip == Some(0));
    (first + 1..q.len()).fold(
        first,
        |i, j| {
            if Some(j) != skip && q[j] > q[i] { j } else { i }
        },
    )
}

fn word(input: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0; 8];
    input.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn size(x: u64) -> io::Result<usize> {
    usize::try_from(x).map_err(|_| Error::new(InvalidData, "dimension overflow"))
}

fn pair_count(menus: &[usize]) -> io::Result<usize> {
    menus.iter().try_fold(0usize, |total, &n| {
        check(n >= 1)?;
        n.checked_mul(n - 1)
            .and_then(|k| total.checked_add(k / 2))
            .ok_or_else(|| Error::new(InvalidData, "too many pairs"))
    })
}
