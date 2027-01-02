//! Matched replay, loss and target timing study. Only sampled transitions
//! and legal online values participate in training or trigger a copy.

use super::*;
use arbolearn_burn::{
    MlpWeights,
    dqn::plan::{CpuRun, DecisionLoss, DecisionPlan},
};

const PROBE: usize = 7;
const TAIL: usize = 112;

#[derive(Clone, Copy)]
enum Clock<'a> {
    Period(usize),
    Stable,
    Reverse(&'a [usize]),
}

impl Clock<'_> {
    fn copy(self, step: usize, last: usize, unstable: usize, total: usize) -> bool {
        match self {
            Self::Period(n) => step.is_multiple_of(n),
            Self::Stable => {
                let age = step - last;
                age >= 28 || (age >= 14 && 3 * unstable <= total)
            }
            Self::Reverse(times) => times.binary_search(&step).is_ok(),
        }
    }
}

fn reversed(times: &[usize]) -> Vec<usize> {
    let mut last = 0;
    let mut periods = Vec::new();
    for &t in times {
        periods.push(t - last);
        last = t;
    }
    let mut sum = 0;
    periods
        .iter()
        .rev()
        .map(|p| {
            sum += p;
            sum
        })
        .collect()
}

struct Winner {
    index: usize,
    gap: f64,
}

fn winner(values: &[f64]) -> Result<Winner> {
    let (&first, rest) = values.split_first().ok_or("empty menu")?;
    let (mut index, mut top, mut second) = (0, first, f64::NEG_INFINITY);
    for (i, &q) in rest.iter().enumerate() {
        if q > top {
            second = top;
            (index, top) = (i + 1, q);
        } else {
            second = second.max(q);
        }
    }
    Ok(Winner {
        index,
        gap: top - second,
    })
}

fn changes(before: &[Winner], after: &[Winner]) -> Result<usize> {
    if before.len() != after.len() {
        return Err("mismatched probes".into());
    }
    Ok(before
        .iter()
        .zip(after)
        .filter(|(a, b)| a.index != b.index || (a.gap.is_finite() && b.gap * 2. <= a.gap))
        .count())
}

struct Study<'a> {
    data: &'a Problem,
    plan: DecisionPlan<'a>,
    initial: &'a MlpWeights,
    features: Vec<f32>,
    menus: Vec<&'a [usize]>,
}

impl<'a> Study<'a> {
    fn new(data: &'a Problem, plan: &'a Plan, initial: &'a MlpWeights) -> Result<Self> {
        let mut features = Vec::new();
        let mut menus = Vec::new();
        for &s in &data.live {
            features.extend_from_slice(data.features.get(s).ok_or("unknown state")?);
            menus.push(data.legal.get(s).ok_or("unknown mask")?.as_slice());
        }
        if data.spec.batch != menus.iter().map(|m| m.len()).sum::<usize>() {
            return Err("need one shuffled sweep per step".into());
        }
        Ok(Self {
            data,
            plan: plan.decisions()?,
            initial,
            features,
            menus,
        })
    }

    fn read(&self, run: &mut CpuRun<'_>) -> Result<Vec<Vec<f64>>> {
        let values = run.predict(&self.features)?;
        values
            .chunks_exact(self.data.output_width())
            .zip(&self.menus)
            .map(|(q, mask)| {
                mask.iter()
                    .map(|&a| Ok(f64::from(*q.get(a).ok_or("unknown action")?)))
                    .collect()
            })
            .collect()
    }

    fn fit(&self, loss: DecisionLoss, clock: Clock<'_>) -> Result<(Value, Vec<usize>)> {
        let mut run = self.plan.start(self.initial, loss)?;
        let probe = |values: &[Vec<f64>]| {
            values
                .iter()
                .map(|row| winner(row))
                .collect::<Result<Vec<_>>>()
        };
        let mut values = self.read(&mut run)?;
        let mut previous = probe(&values)?;
        let mut copies = Vec::new();
        let mut instability = Vec::new();
        let mut first = Vec::new();
        let steps = self.data.spec.steps;
        let mut total = [0.; 2];
        let mut tail = [0.; 2];
        for step in 1..=steps {
            let update = run.advance()?.ok_or("missing update")?;
            let losses = [f64::from(update.huber), f64::from(update.objective)];
            for ((sum, end), x) in total.iter_mut().zip(&mut tail).zip(losses) {
                *sum += x;
                if step > steps.saturating_sub(TAIL) {
                    *end += x;
                }
            }
            if step <= PROBE {
                first.push(losses);
            }
            if step.is_multiple_of(PROBE) || step == steps {
                values = self.read(&mut run)?;
                let now = probe(&values)?;
                let unstable = changes(&previous, &now)?;
                instability.push(unstable);
                let last = copies.last().copied().unwrap_or(0);
                if step.is_multiple_of(PROBE) && clock.copy(step, last, unstable, now.len()) {
                    run.sync();
                    copies.push(step);
                }
                previous = now;
            }
        }
        if run.advance()?.is_some() || run.completed() != steps {
            return Err("incomplete schedule".into());
        }
        // The first and only oracle evaluation of this arm happens after training.
        let quality = self.data.score(&values)?;
        Ok((
            json!({
                "mean":total.map(|x|x/steps as f64),
                "tail":tail.map(|x|x/steps.min(TAIL) as f64),
                "first":first,"copies":copies,"unstable":instability,
                "quality":quality,"values":values
            }),
            copies,
        ))
    }

    fn arms(&self) -> Result<Value> {
        let mut rows = serde_json::Map::new();
        for (name, loss) in [
            ("huber", DecisionLoss::Huber),
            ("centered", DecisionLoss::Centered),
            ("pairwise", DecisionLoss::Pairwise),
            ("ranking", DecisionLoss::Ranking),
        ] {
            let mut clocks = serde_json::Map::new();
            for n in [7, 14, 28] {
                clocks.insert(n.to_string(), self.fit(loss, Clock::Period(n))?.0);
            }
            let (end, times) = self.fit(loss, Clock::Stable)?;
            clocks.insert("stable".into(), end);
            clocks.insert(
                "reverse".into(),
                self.fit(loss, Clock::Reverse(&reversed(&times)))?.0,
            );
            rows.insert(name.into(), clocks.into());
        }
        Ok(rows.into())
    }
}

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let seed = args.next().ok_or("expected model seed")?.parse()?;
    let (spec, serve) = protocol::arguments(args)?;
    if serve
        || spec.engine != Engine::Schedule
        || spec.method == Method::Returns
        || spec.boundary != Boundary::Fit
        || spec.inference != Inference::Resident
        || spec.group_steps.is_some()
        || spec.sync != 14
    {
        return Err(
            "decisions needs a standalone bootstrap schedule with reference sync 14".into(),
        );
    }
    let data = Problem::new(spec)?;
    let Prepared::Schedule(plan, initial) = Student::with_seed(&data, seed)?.prepared else {
        return Err("missing CPU schedule".into());
    };
    let study = Study::new(&data, &plan, &initial)?;
    emit(
        &json!({"spec":spec,"model_seed":seed,"legal":data.legal,"live":data.live,"arms":study.arms()?}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_gap_collapse_and_single_actions() -> Result<()> {
        let before = [winner(&[7., 7.])?, winner(&[0., -2.])?, winner(&[12.])?];
        let after = [winner(&[7., 7.1])?, winner(&[1., 0.])?, winner(&[1.])?];
        assert_eq!(before[0].index, 0);
        assert_eq!(changes(&before, &after)?, 2);
        assert_eq!(changes(&before, &before)?, 1);
        assert!(winner(&[]).is_err());
        Ok(())
    }

    #[test]
    fn copy_clock_and_counterfactual_have_the_same_total_age() {
        assert!(!Clock::Stable.copy(7, 0, 0, 10));
        assert!(Clock::Stable.copy(14, 0, 3, 9));
        assert!(!Clock::Stable.copy(35, 14, 4, 10));
        assert!(Clock::Stable.copy(42, 14, 10, 10));
        assert_eq!(reversed(&[14, 35, 63]), [28, 49, 63]);
        assert!(reversed(&[]).is_empty());
    }

    #[test]
    fn raw_loss_and_frozen_copies_match_reference_for_each_selector() -> Result<()> {
        for method in [Method::Double, Method::Dqn] {
            let data = Problem::new(Spec {
                engine: Engine::Schedule,
                method,
                batch: 44,
                steps: 45,
                sync: 14,
                ..Spec::default()
            })?;
            let Prepared::Schedule(plan, init) = Student::with_seed(&data, 11)?.prepared else {
                unreachable!()
            };
            let study = Study::new(&data, &plan, &init)?;
            let fit = plan.fit_cpu(&init)?;
            let (arm, copies) = study.fit(DecisionLoss::Huber, Clock::Period(14))?;
            assert_eq!(copies, [14, 28, 42]);
            let mut run = study.plan.start(&init, DecisionLoss::Huber)?;
            for step in fit.updates {
                assert_eq!(run.advance()?.unwrap().huber.to_bits(), step.loss.to_bits());
                if step.synced {
                    run.sync();
                }
            }
            assert_eq!(run.models()?, (fit.online, fit.target));
            assert_eq!(arm["values"], json!(study.read(&mut run)?));
            assert_eq!(arm["unstable"].as_array().unwrap().len(), 7);
            let all = study.arms()?;
            for loss in ["huber", "ranking", "centered", "pairwise"] {
                let row = &all[loss];
                assert_eq!(row["7"]["first"], row["stable"]["first"]);
                assert_eq!(row["14"]["first"], row["reverse"]["first"]);
            }
        }
        Ok(())
    }
}
