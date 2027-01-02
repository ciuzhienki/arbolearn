//! Keep a constant-size accumulator per rule. Only predictions and scalar checks go into the audit trail.

use super::*;

const METHODS: [(&str, Weighting, bool); 14] = [
    ("uniform", Weighting::Uniform, false),
    ("ema8", Weighting::Ema(0.125), false),
    ("ema4", Weighting::Ema(0.25), false),
    ("ema2", Weighting::Ema(0.5), false),
    ("swa2", Weighting::Swa(2), false),
    ("swa3", Weighting::Swa(3), false),
    ("swa5", Weighting::Swa(5), false),
    ("swa7", Weighting::Swa(7), false),
    ("stable", Weighting::Stable, false),
    ("confidence", Weighting::Confidence, false),
    ("neutral", Weighting::Neutral, false),
    ("surprise", Weighting::Surprise, false),
    ("exchange_stable", Weighting::Stable, true),
    ("exchange_confidence", Weighting::Confidence, true),
];

pub(super) struct Point {
    pub model: MlpWeights,
    pub q: Vec<Vec<f64>>,
}

type Evidence = (usize, Vec<Vec<f64>>, [f64; 2]);

pub(super) struct Window {
    pub end: usize,
    pub tail: f64,
    points: Vec<Evidence>,
    extra: Vec<Evidence>,
    means: Vec<(Average, Vec<[f64; 2]>)>,
    tables: Option<Table>,
    frozen: [Vec<f64>; 2],
    sum: Vec<f64>,
}

fn projections(data: &[f64]) -> [f64; 2] {
    let mut checks = [0.; 2];
    for (i, &weight) in data.iter().enumerate() {
        checks[0] += weight;
        checks[1] += (f64::from((i % 17) as u32) - 8.) * weight;
    }
    checks
}

fn encoded(input: &Source, q: &[Vec<f64>], checks: [f64; 2]) -> Result<Value> {
    let scores: Vec<_> = q
        .iter()
        .flatten()
        .map(|&x| {
            let single = x as f32;
            assert_eq!(x, f64::from(single));
            single.to_bits()
        })
        .collect();
    assert_eq!(scores.len(), input.data.spec.batch);
    Ok(json!({
        "q": scores,
        "projections": checks,
        "quality": input.data.score(q)?,
    }))
}

impl Window {
    pub fn new(end: usize, tables: Option<Table>) -> Self {
        Self {
            end,
            tail: 0.,
            points: Vec::new(),
            extra: Vec::new(),
            tables,
            frozen: [Vec::new(), Vec::new()],
            means: METHODS
                .iter()
                .map(|(_, rule, _)| (Average::new(*rule, READS), Vec::new()))
                .collect(),
            sum: Vec::new(),
        }
    }

    pub fn scheduled(&self, step: usize) -> bool {
        step <= self.end && step >= self.end / 3 && step.is_multiple_of(self.end / 12)
    }

    pub fn needed(&self, step: usize) -> bool {
        (step <= BUDGETS[0] && step.is_multiple_of(64)) || self.scheduled(step)
    }

    pub fn update(&mut self, step: usize, point: &Point, partner: &[Vec<f64>]) -> Result<()> {
        let checks = (step, point.q.clone(), projections(&point.model.data));
        if !self.scheduled(step) {
            self.extra.push(checks);
            return Ok(());
        }
        if let Some(tables) = self.tables.as_ref() {
            for (mean, table) in self.frozen.iter_mut().zip(tables) {
                mean.resize(point.model.data.len(), 0.);
                let fraction = table[self.points.len()];
                for (sum, x) in mean.iter_mut().zip(&point.model.data) {
                    *sum += fraction * x;
                }
            }
        }
        self.points.push(checks);
        for ((avg, weights), (_, _, exchange)) in self.means.iter_mut().zip(METHODS) {
            let probe = if exchange { partner } else { &point.q };
            let incoming = avg.push(&point.model.data, probe)?;
            weights.push([incoming, avg.mass()]);
        }
        // Reproduce the previous sum-then-divide implementation as a numerical control.
        if self.sum.is_empty() {
            self.sum.resize(point.model.data.len(), 0.);
        }
        assert_eq!(self.sum.len(), point.model.data.len());
        for (sum, weight) in self.sum.iter_mut().zip(&point.model.data) {
            *sum += weight;
        }
        Ok(())
    }

    pub fn resume(&mut self) -> Result<()> {
        for ((average, _), (_, rule, _)) in self.means.iter_mut().zip(METHODS) {
            let mut bytes = Vec::new();
            average.write(&mut bytes)?;
            let mut input = bytes.as_slice();
            let restored = Average::read(&mut input)?;
            assert!(input.is_empty());
            let menus = self
                .points
                .first()
                .map(|(_, q, _)| q.iter().map(Vec::len).collect::<Vec<_>>())
                .unwrap_or_default();
            restored.validate_for(rule, READS, self.points.len(), self.sum.len(), &menus)?;
            assert_eq!(restored, *average);
            *average = restored;
        }
        Ok(())
    }

    pub fn finish(
        mut self,
        input: &Source,
        plan: &DecisionPlan<'_>,
        loss: DecisionLoss,
    ) -> Result<Value> {
        assert_eq!(self.points.len(), READS);
        let mut teacher = self.points[0].1.clone();
        teacher.iter_mut().flatten().for_each(|x| *x = 0.);
        let mut frames = Vec::new();
        for (step, q, checks) in self.points.iter().chain(&self.extra) {
            let mut row = encoded(input, q, *checks)?;
            row["step"] = json!(step);
            row["age"] = json!(step % 28);
            frames.push(row);
        }
        for (_, q, _) in &self.points {
            for (total, value) in teacher.iter_mut().flatten().zip(q.iter().flatten()) {
                *total += value;
            }
        }
        teacher
            .iter_mut()
            .flatten()
            .for_each(|x| *x /= READS as f64);

        let mut model = input.model.clone();
        let mut evaluate = |data: &[f64]| -> Result<Value> {
            assert_eq!(data.len(), model.data.len());
            for (to, &from) in model.data.iter_mut().zip(data) {
                *to = f64::from(from as f32);
            }
            let q = input.probe(&mut plan.start(&model, loss)?)?;
            encoded(input, &q, projections(data))
        };

        for x in &mut self.sum {
            *x /= READS as f64;
        }
        let direct = evaluate(&self.sum)?;
        let mut rules = serde_json::Map::new();
        if self.tables.is_some() {
            for (name, data) in ["fixed_stable", "fixed_confidence"]
                .into_iter()
                .zip(&self.frozen)
            {
                rules.insert(name.to_string(), evaluate(data)?);
            }
        }
        let mut changed = 0;
        for ((average, weights), (name, _, _)) in self.means.into_iter().zip(METHODS) {
            let data = average.weights().ok_or("empty stream")?;
            if name == "uniform" {
                changed = self
                    .sum
                    .iter()
                    .zip(data)
                    .filter(|&(&a, &b)| a as f32 != b as f32)
                    .count();
            }
            let mut saved = Vec::new();
            average.write(&mut saved)?;
            let mut row = evaluate(data)?;
            row["trace"] = json!(weights);
            row["bytes"] = json!(saved.len());
            rules.insert(name.to_string(), row);
        }
        Ok(json!({
            "end": self.end,
            "tail": self.tail / TAIL as f64,
            "checkpoints": frames,
            "averages": rules,
            "nine": input.data.score(&teacher)?,
            "direct": direct,
            "rounded_changes": changed,
        }))
    }
}

#[test]
fn readout_dates_match_the_original_schedule_and_its_half() {
    for end in BUDGETS {
        let window = Window::new(end, None);
        let steps = (1..=END)
            .filter(|&s| window.scheduled(s))
            .collect::<Vec<_>>();
        let expected = (0..READS)
            .map(|j| (512 + 128 * j) * end / END)
            .collect::<Vec<_>>();
        assert_eq!(steps, expected);
    }
}
