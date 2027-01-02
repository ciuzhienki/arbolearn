//! Keep whole-policy performance as a separate check. A locally attractive command under a uniform continuation can break a useful sequence.

use super::{Branch, Evidence, Panel, Report, Result, Rule};

pub(super) struct Choice {
    pub mean: &'static str,
    lower: &'static str,
    proposal: &'static str,
    split: &'static str,
    evidence: [Option<Evidence>; 2],
}

pub(super) fn select(
    original: usize,
    initial: &[Evidence],
    adapted: &[Evidence],
) -> Result<Choice> {
    let evidence =
        [initial, adapted].map(|rows| rows.iter().find(|e| e.branch.action == original).copied());
    let labels = ["source", "observed"];
    let candidates = || {
        labels
            .into_iter()
            .zip(evidence)
            .filter_map(|(name, row)| Some((name, row?)))
    };
    let pick = |score: fn(Evidence) -> f64| -> Result<&'static str> {
        // The root tie order keeps the fallback, then the unmodified controller.
        let mut choices = vec![Branch::new("uniform", 0.)];
        choices.extend(candidates().map(|(name, e)| Branch::new(name, score(e))));
        let targets = Rule::Argmax.targets(0, choices)?;
        targets
            .policy
            .into_iter()
            .find_map(|(name, p)| (p > 0.).then_some(name))
            .ok_or_else(|| "no recommendation".into())
    };
    // The second half may veto only the nominated policy. There is no second chance to fit a different winner on the confirmation samples.
    let proposal = pick(|e| e.nominate)?;
    let split = candidates()
        .find_map(|(name, e)| (name == proposal && e.confirm > 0.).then_some(name))
        .unwrap_or("uniform");
    Ok(Choice {
        mean: pick(|e| e.branch.value)?,
        lower: pick(|e| e.branch.value - e.se)?,
        proposal,
        split,
        evidence,
    })
}

impl Choice {
    pub fn report(
        &self,
        task: &str,
        first: u64,
        uniform: f64,
        source: f64,
        observed: f64,
        report: &mut Report<'_>,
    ) -> Result<()> {
        let delta = |name| -> Result<f64> {
            match name {
                "uniform" => Ok(0.),
                "source" => Ok(source),
                "observed" => Ok(observed),
                _ => Err("unexpected selection".into()),
            }
        };
        write!(
            report.out,
            "{task},{first},{},{uniform},{source},{observed},{}",
            self.mean,
            delta(self.mean)?
        )?;
        if matches!(report.panel, Panel::Confirmation | Panel::Estimate { .. }) {
            write!(
                report.out,
                ",{},{},{},{},{}",
                self.lower,
                delta(self.lower)?,
                self.proposal,
                self.split,
                delta(self.split)?
            )?;
            for row in self.evidence {
                if let Some(e) = row {
                    write!(
                        report.out,
                        ",{},{},{},{}",
                        e.branch.value, e.se, e.nominate, e.confirm
                    )?;
                } else {
                    write!(report.out, ",0,0,0,0")?;
                }
            }
        }
        writeln!(report.out)?;
        Ok(())
    }
}

#[test]
fn complete_candidates_compete_on_validation_only_and_keep_the_fallback_on_ties() -> Result<()> {
    let score = |id, value| Evidence {
        branch: Branch::new(id, value),
        se: 0.,
        nominate: value,
        confirm: value,
    };
    let a = score(4, -1.);
    let b = score(4, 0.);
    let c = score(4, 1.);
    let d = score(4, 2.);
    assert_eq!(select(4, &[a], &[b])?.mean, "uniform");
    assert_eq!(select(4, &[d], &[d])?.mean, "source");
    assert_eq!(select(4, &[d], &[c])?.mean, "source");
    assert_eq!(select(4, &[d], &[])?.mean, "source");
    assert_eq!(select(4, &[c], &[d])?.mean, "observed");
    assert_eq!(select(4, &[a, score(7, 100.)], &[])?.mean, "uniform");
    Ok(())
}

#[test]
fn independent_confirmation_cannot_nominate_the_runner_up() -> Result<()> {
    let high = Evidence {
        branch: Branch::new(4, 1.),
        se: 2.,
        nominate: 3.,
        confirm: -1.,
    };
    let low = Evidence {
        branch: Branch::new(4, 0.5),
        se: 0.1,
        nominate: 0.4,
        confirm: 0.6,
    };
    let choice = select(4, &[high], &[low])?;
    assert_eq!(choice.mean, "source");
    assert_eq!(choice.lower, "observed");
    assert_eq!(choice.proposal, "source");
    assert_eq!(choice.split, "uniform");
    Ok(())
}
