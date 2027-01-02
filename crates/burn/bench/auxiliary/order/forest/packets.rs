//! Compare independent trees with concurrent requests on one shared tree.
//! See crates/bench/compare/representation/auxiliary/packets/protocol.md.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Schedule {
    Serial,
    Pair,
    Wide,
    Limited,
    Split,
}

impl Schedule {
    fn bind(
        self,
        task: Task,
        cap: Option<u32>,
    ) -> Result<Forest<impl Model<State, usize, Utility = f64>>> {
        let layout = if self == Self::Split {
            Layout::Fresh
        } else {
            Layout::Single
        };
        let mut run = policy(task, layout, Readout::Visits, cap)?;
        let plan = &mut run.first.planner;
        plan.packet = match self {
            Self::Serial | Self::Split => 1,
            Self::Pair => 2,
            Self::Wide | Self::Limited => 8,
        };
        plan.config.spill = arbolearn::search::Spill::Root;
        if self == Self::Limited {
            plan.batch_limit = NonZeroUsize::new(BATCH);
        }
        Ok(run)
    }

    fn fixed(self, task: Task, cap: Option<u32>, draws: &[Draw]) -> Result<(Vec<Value>, Value)> {
        Self::on_roots(self.bind(task, cap)?, draws)
    }

    fn on_roots<M: Model<State, usize, Utility = f64>>(
        mut policy: Forest<M>,
        draws: &[Draw],
    ) -> Result<(Vec<Value>, Value)> {
        let mut entries = Vec::with_capacity(draws.len());
        for chunk in draws.chunks(BATCH) {
            policy.run(chunk, |d, actions, native, predictions, (play, value)| {
                let q = actions.iter().map(|a| a.value).collect::<Vec<_>>();
                let visits = actions.iter().map(|a| a.visits).collect::<Vec<_>>();
                entries.push(
                    json!({"priority":d.priority,"q":q,"visits":visits,"native":native,
                  "play":play,"value":value,"predictions":predictions}),
                );
            })?;
        }
        let calls = counts(std::iter::once(&policy.first).chain(&policy.partner));
        let n = draws.len() * (1 + usize::from(policy.partner.is_some()));
        Ok((entries, policy.audit.report(calls, n)?))
    }
}

impl<E: Control> Block<E> {
    pub(crate) fn packets(&self) -> Result<Value> {
        let sample = self
            .task
            .collect(self.env.clone(), self.seed + 2, DIAGNOSTIC)?;
        let mut rng = Rng::new(self.seed + 3);
        let draws: Vec<_> = sample
            .iter()
            .take(128)
            .map(|row| Draw::new(self.task, row.observation, &mut rng))
            .collect();
        let mut arms = Vec::new();
        for cap in [None, Some(SHORT)] {
            for arm in [
                Schedule::Serial,
                Schedule::Pair,
                Schedule::Wide,
                Schedule::Limited,
                Schedule::Split,
            ] {
                let (fixed, audit) = arm.fixed(self.task, cap, &draws)?;
                let policy = arm.bind(self.task, cap)?;
                let mut result = self.play_forest(&format!("{arm:?}"), policy, STARTS, BATCH)?;
                if arm == Schedule::Limited {
                    let previous: &Value = arms.last().ok_or("missing uncapped call control")?;
                    if previous.get("fixed").and_then(Value::as_array) != Some(&fixed)
                        || previous.get("score") != result.get("score")
                    {
                        return Err("grouping the same requests changed a decision".into());
                    }
                }
                let fields = result.as_object_mut().ok_or("incomplete evaluation")?;
                fields.insert("fixed".into(), Value::Array(fixed));
                fields.insert("fixed_audit".into(), audit);
                arms.push(result);
            }
        }
        Ok(json!({"task":format!("{:?}",self.task),"seed":self.seed,
            "diagnostic":sample.len(),"arms":arms}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slicing_a_packet_changes_calls_and_preserves_all_physical_action_evidence() -> Result<()> {
        let task = Task::Pendulum;
        let mut rng = Rng::new(167);
        let draws: Vec<_> = task
            .collect(swing(), 445, BATCH)?
            .into_iter()
            .map(|row| Draw::new(task, row.observation, &mut rng))
            .collect();
        for cap in [None, Some(SHORT)] {
            let (wide, audit) = Schedule::Wide.fixed(task, cap, &draws)?;
            let (limited, other) = Schedule::Limited.fixed(task, cap, &draws)?;
            assert_eq!(wide, limited);
            // The driver caps fresh trees at one visit per 32 announced.
            let mut four = Schedule::Wide.bind(task, cap)?;
            four.first.planner.packet = 4;
            let (same, actual) = Schedule::on_roots(four, &draws)?;
            assert_eq!(wide, same);
            assert_eq!(audit, actual);
            let calls = |a: &Value| {
                a["work"]["recurrent_batches"]
                    .as_u64()
                    .ok_or("missing call count")
            };
            assert!(calls(&audit)? < calls(&other)?);
            for arm in [Schedule::Serial, Schedule::Pair, Schedule::Split] {
                let (fixed, _) = arm.fixed(task, cap, &draws)?;
                assert_eq!(fixed.len(), BATCH);
            }
        }
        Ok(())
    }

    #[test]
    fn a_shared_packet_charges_every_recurrent_row_once() -> Result<()> {
        let task = Task::Cart;
        let mut rng = Rng::new(26);
        let draws: Vec<_> = task
            .collect(cart(), 561, BATCH + 3)?
            .into_iter()
            .map(|row| Draw::new(task, row.observation, &mut rng))
            .collect();
        for arm in [
            Schedule::Serial,
            Schedule::Pair,
            Schedule::Wide,
            Schedule::Limited,
        ] {
            let (rows, audit) = arm.fixed(task, Some(SHORT), &draws)?;
            let spent = rows
                .iter()
                .map(|r| r["predictions"].as_u64().ok_or("missing prediction count"))
                .sum::<std::result::Result<u64, _>>()?;
            assert_eq!(audit["work"]["roots"], BATCH + 3);
            assert_eq!(audit["work"]["transitions"], spent);
        }
        Ok(())
    }
}
