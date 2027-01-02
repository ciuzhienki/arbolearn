//! Write feature rows one at a time. Keep existing arrays borrowed and preserve the numeric representation of older records.

use super::*;
use serde::{Serialize, Serializer, ser::SerializeMap};

// Use only iterators over borrowed slices. Cloning the iterator copies its cursor.
struct Rows<I>(I);

impl<I: Iterator + Clone> Serialize for Rows<I>
where
    I::Item: Serialize,
{
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.clone())
    }
}

// serde_json::Value widens single precision numbers. Keep the old decimals so a Python check can compare a new export with an older record directly.
pub(super) fn parameters(values: &[f32]) -> impl Serialize + '_ {
    Rows(values.iter().copied().map(f64::from))
}

#[derive(Serialize)]
struct History<'a> {
    moves: &'a [Move],
    values: &'a [(Move, i32)],
}

pub(super) struct Record<'a> {
    pub init_seed: u64,
    pub fit: fit::Fit<'a>,
    pub run: Measured,
    pub holdout: usize,
    pub math: &'a str,
}

impl Serialize for Record<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let cases = self.fit.cases;
        let schedule = self.fit.schedule;
        let features = Rows(cases.iter().map(|c| Planes.features(&c.root.state)));
        let positions = Rows(cases.iter().map(|c| History {
            moves: &c.history,
            values: &c.outcomes,
        }));
        let examples = &schedule.examples;
        let value_features = Rows(examples.iter().map(|(s, _)| Planes.features(s)));
        let labels = Rows(examples.iter().map(|(s, v)| v.of(s.to_move())));
        let ordered = matches!(
            schedule.sampling,
            Sampling::Rounds | Sampling::Stratified | Sampling::Siblings
        );
        let source = if ordered {
            "children"
        } else {
            schedule.source()
        };
        let run = &self.run;
        let math = (run.trainer == "cuDNN").then_some(self.math);
        let mut map = serializer.serialize_map(Some(
            23 + usize::from(schedule.augment.name().is_some())
                + usize::from(schedule.shuffle_seed.is_some())
                + usize::from(ordered)
                + usize::from(schedule.value_positions.is_some()),
        ))?;
        if let Some(name) = schedule.augment.name() {
            map.serialize_entry("augmentation", name)?;
        }
        map.serialize_entry("blocks", &self.fit.config.blocks)?;
        map.serialize_entry("epsilon", &1e-5)?;
        map.serialize_entry("features", &features)?;
        map.serialize_entry("filter_gradient", &run.filter)?;
        map.serialize_entry("final", &parameters(&run.weights))?;
        map.serialize_entry("first", &parameters(&run.first))?;
        map.serialize_entry("holdout", &self.holdout)?;
        map.serialize_entry("init_seed", &self.init_seed)?;
        map.serialize_entry("losses", &parameters(&run.losses))?;
        map.serialize_entry("math", &math)?;
        map.serialize_entry("ms", &run.times)?;
        map.serialize_entry("policy_batches", &schedule.policy)?;
        map.serialize_entry("positions", &positions)?;
        map.serialize_entry("preparation_ms", &run.preparation)?;
        map.serialize_entry("rate", &RATE)?;
        map.serialize_entry("repeat_weights_max_spread", &run.spread)?;
        if let Some(seed) = schedule.shuffle_seed {
            map.serialize_entry("shuffle_seed", &seed)?;
        }
        map.serialize_entry("source", source)?;
        if ordered {
            map.serialize_entry("value_order", schedule.sampling.name())?;
        }
        if let Some(rows) = &schedule.value_positions {
            map.serialize_entry("value_positions", rows)?;
        }
        map.serialize_entry("trainer", run.trainer)?;
        map.serialize_entry("value_batches", &schedule.value)?;
        map.serialize_entry("value_features", &value_features)?;
        map.serialize_entry("value_labels", &labels)?;
        map.serialize_entry("weights", &parameters(self.fit.weights))?;
        map.serialize_entry("width", &self.fit.config.width)?;
        map.end()
    }
}

#[cfg(test)]
#[test]
fn parameter_exports_preserve_the_previous_decimals_and_signed_zero() -> Result<()> {
    let w = [-0., f32::from_bits(1), 0.1, f32::MIN, f32::MAX];
    assert_eq!(
        serde_json::to_vec(&parameters(&w))?,
        serde_json::to_vec(&json!(w))?
    );
    Ok(())
}
