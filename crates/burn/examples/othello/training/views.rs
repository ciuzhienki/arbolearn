//! Assign board symmetries to the policy and value samples.

use super::{BATCH, Result, Schedule};
use crate::symmetry::Symmetry;

type Batch = [Symmetry; BATCH];

pub(super) enum Augmentation {
    Off,
    D4,
    Planned {
        name: &'static str,
        policy: Vec<Batch>,
        value: Vec<Batch>,
    },
}

impl Augmentation {
    pub(super) fn name(&self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::D4 => Some("d4"),
            Self::Planned { name, .. } => Some(name),
        }
    }

    pub(super) fn maps(&self, i: usize) -> Result<Option<[Batch; 2]>> {
        match self {
            Self::Off => Ok(None),
            Self::D4 => Ok(Some([std::array::from_fn(|j| Symmetry::at(i, j)); 2])),
            Self::Planned { policy, value, .. } => Ok(Some([
                *policy.get(i).ok_or("missing policy views")?,
                *value.get(i).ok_or("missing value views")?,
            ])),
        }
    }
}

impl Schedule {
    pub(super) fn set_views(&mut self, name: Option<&str>) -> Result<()> {
        self.augment = match name {
            None => Augmentation::Off,
            Some("d4") => Augmentation::D4,
            Some("d4-cycle") => self.planned("d4-cycle")?,
            Some("d4-balanced") => self.planned("d4-balanced")?,
            Some("d4-alternate") => self.planned("d4-alternate")?,
            _ => return Err("unknown training augmentation".into()),
        };
        Ok(())
    }

    fn planned(&self, name: &'static str) -> Result<Augmentation> {
        Ok(Augmentation::Planned {
            name,
            policy: plan(&self.policy, name)?,
            value: plan(&self.value, name)?,
        })
    }

    // Resampling a value example changes all later occurrences of
    // the same ID. Keep the independent policy schedule untouched.
    pub(super) fn replace_value_rows(&mut self, rows: Vec<[usize; BATCH]>) -> Result<()> {
        if rows.len() != self.value.len() {
            return Err("unexpected value batch count".into());
        }
        if let Augmentation::Planned { name, value, .. } = &mut self.augment {
            *value = plan(&rows, name)?;
        }
        self.value = rows;
        Ok(())
    }
}

fn plan(batches: &[[usize; BATCH]], name: &str) -> Result<Vec<Batch>> {
    use arbolearn::rl::training::{alternating_views, balanced_views, cyclic_views};
    let views = match name {
        "d4-cycle" => cyclic_views(batches, 8, 3),
        "d4-alternate" => alternating_views(batches, 8, 3),
        "d4-balanced" => balanced_views(batches, 8),
        _ => return Err("unknown training augmentation".into()),
    };
    Ok(views
        .ok_or("invalid view schedule")?
        .into_iter()
        .map(|row| row.map(|code| Symmetry::at(0, code)))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn a_shuffled_example_visits_every_view_before_repeating() {
        let rows = (0..9)
            .map(|i| std::array::from_fn(|j| (j + i * 7) % BATCH))
            .collect::<Vec<_>>();
        let views = plan(&rows, "d4-cycle").unwrap();
        let mut history = BTreeMap::<usize, Vec<_>>::new();
        for (t, (indices, maps)) in rows.into_iter().zip(views).enumerate() {
            for (j, (id, map)) in indices.into_iter().zip(maps).enumerate() {
                let a = map.action(10);
                if t == 0 {
                    assert_eq!(a, Symmetry::at(t, j).action(10));
                }
                let path = history.entry(id).or_default();
                if t < 8 {
                    assert!(!path.contains(&a));
                } else {
                    assert_eq!(path.first(), Some(&a));
                }
                path.push(a);
            }
        }
        assert_eq!(history.len(), BATCH);
    }
}
