// Append this read-only view inside the private copy of the reference module.
use crate::image::{Image, Number, Report, Shape};

impl Graph {
    pub fn shape(&self) -> Result<Shape, String> {
        let shape = Shape {
            levels: self.levels.clone(),
            s: self.prediction.len(),
            a: self.prior.len(),
            e: self.weight.len(),
        };
        shape.check()?;
        Ok(shape)
    }

    pub fn image<F: Number>(&self) -> Result<Image<F>, String> {
        let index = self
            .actions
            .iter()
            .chain(&self.outcomes)
            .chain(&self.next)
            .map(|&i| i as u32)
            .collect();
        let mut data =
            Vec::with_capacity(3 * self.mix.len() + 2 * self.prior.len() + 3 * self.weight.len());
        for field in [
            &self.prediction,
            &self.mix,
            &self.penalty,
            &self.prior,
            &self.log_prior,
            &self.weight,
            &self.reward,
            &self.discount,
        ] {
            for &x in field {
                let value = F::narrow(x);
                let y = value.into();
                if !y.is_finite()
                    || (F::EPS > f64::EPSILON && x != 0. && y.abs() < f32::MIN_POSITIVE as f64)
                {
                    return Err("numeric input is outside the supported range".into());
                }
                data.push(value);
            }
        }
        if self
            .mix
            .iter()
            .any(|&m| m < 1. && F::narrow(m).into() == 1.)
        {
            return Err("mixture became one after conversion".into());
        }
        Ok(Image { index, data })
    }

    // Structural checks are separate from the independent high precision comparison.
    pub fn verify<F: Number>(&self, report: &Report) -> Result<(), String> {
        for (role, row) in report.iter().enumerate() {
            if row.values.iter().chain(&row.q).any(|x| !x.is_finite())
                || row.policy.iter().any(|p| !(0.0..=1.0).contains(p))
            {
                return Err("invalid return or probability".into());
            }
            for i in 0..self.prediction.len() {
                let range = self.actions[i]..self.actions[i + 1];
                if range.is_empty() {
                    if row.best[i] != -1
                        || row.mode[i] != -1
                        || row.values[i] != F::narrow(self.prediction[i]).into()
                    {
                        return Err("invalid terminal state".into());
                    }
                    continue;
                }
                let q = &row.q[range.clone()];
                let pi = &row.policy[range.clone()];
                let best = argmax(q);
                let tolerance = (8. * F::EPS * (7 + q.len().div_ceil(32)) as f64).min(1e-3);
                if row.best[i] != best as isize
                    || row.mode[i] != argmax(pi) as isize
                    || (pi.iter().sum::<f64>() - 1.).abs() > tolerance
                {
                    return Err(format!(
                        "invalid policy or indices for rule {role} at state {i}"
                    ));
                }
                if role == 1 {
                    if pi
                        .iter()
                        .enumerate()
                        .any(|(k, &p)| p != f64::from(k == best))
                    {
                        return Err("incorrect maximum policy".into());
                    }
                } else if (role == 0 || q.iter().all(|&x| x == q[0]))
                    && pi
                        .iter()
                        .zip(&self.prior[range])
                        .any(|(&p, &x)| p != F::narrow(x).into())
                {
                    return Err("prior changed".into());
                }
            }
        }
        Ok(())
    }
}
