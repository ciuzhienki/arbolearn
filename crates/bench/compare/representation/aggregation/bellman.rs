//! Retrospective comparison with the same targets and validation rows for both maps.
use super::{Features, Frame, GAMMA, Result, Row};
use std::collections::BTreeMap;

pub(super) const HEADER: &str = concat!(
    "task,block,view,action,rows,common,missing_raw,missing_prediction,",
    "raw_reward,raw_discount,raw_coordinate,raw_motion,",
    "prediction_reward,prediction_discount,prediction_coordinate,prediction_motion"
);

type Target = [f64; 10];

fn target(row: &Row, z: &impl Fn(Frame) -> Result<Features>) -> Result<Target> {
    let d = row.next.continuation();
    let next = z(row.next.observation)?;
    let mut motion = next;
    for (dx, x) in motion.iter_mut().zip(z(row.observation)?) {
        *dx -= x;
    }
    let [x, y, u, v] = next.map(|x| d * x);
    let [dx, dy, du, dv] = motion;
    Ok([row.next.reward, d, x, y, u, v, dx, dy, du, dv])
}

#[derive(Default)]
struct Mean {
    n: usize,
    sum: Target,
}

impl Mean {
    fn add(&mut self, values: Target) {
        self.n += 1;
        for (sum, x) in self.sum.iter_mut().zip(values) {
            *sum += x;
        }
    }

    fn errors(&self, values: Target, axes: usize) -> [f64; 4] {
        let mut square = self.sum;
        for (e, y) in square.iter_mut().zip(values) {
            *e = (*e / self.n as f64 - y).powi(2);
        }
        // Apply gamma after centering to keep exact ties on constant continuations.
        let [r, d, x, y, u, v, dx, dy, du, dv] = square;
        [
            r,
            GAMMA.powi(2) * d,
            GAMMA.powi(2) * (x + y + u + v) / axes as f64,
            (dx + dy + du + dv) / axes as f64,
        ]
    }
}

#[derive(Default)]
struct Score {
    rows: usize,
    common: usize,
    missing: [usize; 2],
    sums: [[f64; 4]; 2],
}

impl Score {
    fn update(&mut self, fit: [Option<&Mean>; 2], values: Target, axes: usize) {
        self.rows += 1;
        for (count, model) in self.missing.iter_mut().zip(fit) {
            *count += usize::from(model.is_none());
        }
        let [Some(raw), Some(pred)] = fit else { return };
        self.common += 1;
        for (sums, model) in self.sums.iter_mut().zip([raw, pred]) {
            for (s, loss) in sums.iter_mut().zip(model.errors(values, axes)) {
                *s += loss;
            }
        }
    }
}

pub(super) fn audit(
    label: &str,
    train: &[Row],
    diagnostic: &[Row],
    width: usize,
    axes: usize,
    z: impl Fn(Frame) -> Result<Features>,
    ids: impl Fn(Frame) -> Result<[usize; 2]>,
) -> Result<()> {
    if axes == 0 {
        return Err("constant observations".into());
    }
    let mut models: [BTreeMap<_, Mean>; 2] = Default::default();
    for row in train {
        let y = target(row, &z)?;
        for (table, k) in models.iter_mut().zip(ids(row.observation)?) {
            table.entry((k, row.action)).or_default().add(y);
        }
    }
    let [raw, pred] = models;
    let mut by_action: Vec<_> = (0..width).map(|_| Score::default()).collect();
    for row in diagnostic {
        let [a, b] = ids(row.observation)?.map(|s| (s, row.action));
        let score = by_action.get_mut(row.action).ok_or("unknown action")?;
        score.update([raw.get(&a), pred.get(&b)], target(row, &z)?, axes);
    }
    for (a, score) in by_action.into_iter().enumerate() {
        let [m, n] = score.missing;
        let [[r, d, c, x], [rr, dd, cc, xx]] = score.sums;
        println!(
            "{label},{a},{},{},{m},{n},{r},{d},{c},{x},{rr},{dd},{cc},{xx}",
            score.rows, score.common
        );
    }
    Ok(())
}

#[test]
fn compare_only_shared_rows_and_keep_time_limit_continuation() -> Result<()> {
    use super::{End, View, pole};
    use arbolearn::rl::Step;
    let z = |f| Ok(View::Position.project(f));
    let row = |end, reward| Row {
        observation: pole(&mut None, [0.; 4]),
        action: 0,
        info: (),
        next: Step {
            end,
            ..Step::new(pole(&mut None, [2., 0., 0., 0.]), reward)
        },
    };
    let mut model = Mean::default();
    model.add(target(&row(End::Terminated, 3.), &z)?);
    let y = target(&row(End::Truncated, 1.), &z)?;
    let mut score = Score::default();
    score.update([Some(&model), None], y, 2);
    score.update([Some(&model); 2], y, 2);
    assert_eq!((score.rows, score.common, score.missing), (2, 1, [0, 1]));
    let expected = [4., GAMMA.powi(2), 2. * GAMMA.powi(2), 0.];
    assert_eq!(score.sums, [expected; 2]);
    let signed = ((2. - GAMMA).powi(2) + (2. + GAMMA).powi(2)) / 2.;
    assert!((signed - (4. + GAMMA.powi(2))).abs() < 1e-12);
    Ok(())
}
