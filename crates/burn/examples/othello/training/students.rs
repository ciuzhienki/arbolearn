//! Replay the original mini-batches for every student. Replace only the policy targets, keeping the solver values and the held-out positions fixed.

use super::*;
use std::{borrow::Cow, num::NonZeroU32};

fn relabel(cases: &[Case], labels: Vec<Label>) -> Result<Vec<Case>> {
    if cases.len() != labels.len() {
        return Err("missing teacher policy".into());
    }
    let mut training = cases.to_vec();
    for (case, label) in training.iter_mut().zip(labels) {
        case.target.info.policy = label.policy;
    }
    Ok(training)
}

pub(in super::super::super) fn distill(args: &[String]) -> Result<()> {
    let (args, depth) = if let [positional @ .., flag, limit] = args
        && flag == "--max-depth"
    {
        (positional, std::num::NonZeroU32::new(limit.parse()?))
    } else {
        (args, None)
    };
    let (file, budget, import) = match args {
        [file, budget] => (file, budget, None),
        [file, budget, weights] => (file, budget, Some(weights)),
        _ => {
            return Err("usage: --distill-training RECORD VISITS [WEIGHTS] [--max-depth N]".into());
        }
    };
    let budget = budget.parse::<u32>()?;
    if budget == 0 {
        return Err("the visit target needs a positive budget".into());
    }
    let mut row: Archive = serde_json::from_reader(input(file)?)?;
    let mut record = Record::take(&mut row)?;
    let schedule = schedule(&row.metadata, &record)?;
    drop(row);
    if let Some(path) = import {
        record.weights = serde_json::from_reader(input(path)?)?;
    }
    let teacher = record.learner(&record.weights)?;
    println!(
        "train_steps={} value_source={} imported={}",
        schedule.policy.len(),
        schedule.source(),
        import.is_some()
    );
    schedule.students(&teacher, &record.training, &record.test, budget, depth)
}

impl Schedule {
    // Prepare the encoded mini-batches once per set of labels. Reuse the same optimizer setup for the teacher and for each fresh student.
    pub(in super::super) fn trainer<'a>(
        &'a self,
        template: &'a Agent,
        training: Cow<'a, [Case]>,
    ) -> Result<impl FnMut(ResidualNet) -> Result<Agent> + 'a> {
        let device = default_device();
        #[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
        let plan = self.pack(template, &training, self.policy.len(), None)?;
        #[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
        let mut cuda = {
            let mut fit = plan.prepare_cuda(0)?;
            fit.capture()?;
            fit
        };
        #[cfg(not(any(feature = "cpu-fast", feature = "cuda-fast")))]
        let _ = template;
        Ok(move |model: ResidualNet| {
            #[cfg(feature = "cpu-fast")]
            let fit = plan.fit_cpu(&model.export()?)?;
            #[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
            let fit = cuda.fit(&model.export()?)?;
            #[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
            {
                if fit.losses.iter().any(|v| !v.is_finite()) {
                    return Err("non-finite training loss".into());
                }
                let trained = ResidualNet::from_weights(model.config(), &fit.weights, &device)?;
                Ok(PolicyValue::for_mover(trained, Planes, &device, RATE)?)
            }
            #[cfg(not(any(feature = "cpu-fast", feature = "cuda-fast")))]
            {
                let mut agent = PolicyValue::for_mover(model, Planes, &device, RATE)?;
                for i in 0..self.policy.len() {
                    if !self.step(&mut agent, &training, i)?.is_finite() {
                        return Err("non-finite training loss".into());
                    }
                }
                Ok(agent)
            }
        })
    }

    pub(in super::super) fn students(
        &self,
        teacher: &Agent,
        training: &[Case],
        test: &[Case],
        budget: u32,
        depth: Option<NonZeroU32>,
    ) -> Result<()> {
        let device = default_device();
        println!("max_depth={}", depth.map_or(0, NonZeroU32::get));
        let start = Instant::now();
        decisions::study(teacher, training, test, &[budget], depth, |labels| {
            let cases = relabel(training, labels)?;
            let mut fit = self.trainer(teacher, Cow::Owned(cases))?;
            let config = teacher.model().config();
            let device = &device;
            Ok(move |seed| fit(ResidualNet::new(config, device, seed)?))
        })?;
        println!("elapsed_s={:.3}", start.elapsed().as_secs_f64());
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn students_keep_batch_order_and_solved_values() -> Result<()> {
    assert!(distill(&[]).is_err());
    assert!(distill(&["bad".into(), "0".into()]).is_err());
    let mut training = dataset(39, 2718)?;
    let test = training.split_off(37);
    let record = Record {
        config: config(4, 0),
        weights: Vec::new(),
        auxiliary: None,
        training,
        test,
    };
    for source in ["children", "roots"] {
        let original = Schedule::from_split(&record.training, &record.test, 3, source)?;
        let mut row = json!({"policy_batches":original.policy, "value_batches":original.value, "rate":RATE, "epsilon":1e-5, "source":source});
        let checked = schedule(&row, &record)?;
        assert_eq!(checked.policy, original.policy);
        assert_eq!(checked.value, original.value);
        *row.get_mut("policy_batches").ok_or("missing batches")? = json!([]);
        assert!(schedule(&row, &record).is_err());
    }
    assert!(relabel(&record.training, Vec::new()).is_err());
    let labels = record
        .training
        .iter()
        .map(|c| Label {
            value: None,
            policy: vec![(c.target.action, 1.)],
        })
        .collect();
    let data = relabel(&record.training, labels)?;
    for (before, after) in record.training.iter().zip(data) {
        assert_eq!(before.target.info.value, after.target.info.value);
        assert_eq!(after.target.info.policy, vec![(before.target.action, 1.)]);
    }
    Ok(())
}
