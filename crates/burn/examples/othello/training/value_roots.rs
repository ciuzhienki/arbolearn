//! Replace only the value minibatches. These roots can be forced losses, so do not apply the decision benchmark's outcome filter to them.

use super::*;

#[derive(Clone)]
pub(super) struct ValueRoots {
    histories: Vec<History>,
    examples: Vec<(Othello, ZeroSum)>,
}

impl ValueRoots {
    pub(super) fn new(histories: Vec<History>, train: &[Case], test: &[Case]) -> Result<Self> {
        let count = train.len();
        if histories.len() != count || count == 0 {
            return Err("need one independent value position per policy training row".into());
        }
        let mut seen = HashSet::new();
        let mut examples = Vec::with_capacity(count);
        for (i, row) in histories.iter().enumerate() {
            let state = validate_history(row).map_err(|e| format!("value position {i}: {e}"))?;
            if row.values.len() < 2 || !seen.insert(diagnosis::observation(state)) {
                return Err(format!("expected a distinct decision at value position {i}").into());
            }
            let best = row
                .values
                .iter()
                .map(|&(_, v)| v)
                .max()
                .ok_or("missing value labels")?;
            let sign = if state.to_move() == 0 { 1. } else { -1. };
            examples.push((state, ZeroSum(sign * f64::from(best))));
        }
        let result = Self {
            histories,
            examples,
        };
        result.check_split(train)?;
        result.check_split(test)?;
        Ok(result)
    }

    pub(super) fn check_split(&self, test: &[Case]) -> Result<()> {
        let used = self
            .examples
            .iter()
            .map(|(s, _)| diagnosis::observation(*s))
            .collect::<HashSet<_>>();
        if test
            .iter()
            .map(|c| c.root.state)
            .chain(diagnosis::children(test)?.into_iter().map(|(s, _)| s))
            .any(|state| used.contains(&diagnosis::observation(state)))
        {
            return Err("value roots overlap policy or evaluation roots or children".into());
        }
        Ok(())
    }
}

impl Schedule {
    pub(super) fn use_value_roots(&mut self, values: ValueRoots) -> Result<()> {
        // In a tree schedule the first entries are the roots. Keep every child, batch index, and orientation assignment unchanged.
        match self.sampling {
            Sampling::Roots if self.examples.len() == values.examples.len() => {
                self.examples = values.examples
            }
            Sampling::Tree => {
                let prefix = self
                    .examples
                    .get_mut(..values.examples.len())
                    .ok_or("short tree schedule")?;
                prefix.copy_from_slice(&values.examples);
            }
            _ => return Err("use --value-roots with a roots or tree schedule".into()),
        }
        self.value_positions = Some(values.histories);
        Ok(())
    }

    pub(super) fn source(&self) -> &'static str {
        if self.sampling == Sampling::Roots && self.value_positions.is_some() {
            "separate"
        } else {
            self.sampling.name()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn histories(cases: &[Case]) -> Vec<History> {
        cases
            .iter()
            .map(|c| History {
                moves: c.history.clone(),
                values: c.outcomes.clone(),
            })
            .collect()
    }

    #[test]
    fn alternate_value_roots_keep_losing_labels_and_policy_order() -> Result<()> {
        let cases = dataset(BATCH + 2, 9781)?;
        let (train, test) = cases.split_at(BATCH);
        let mut roots = histories(&dataset(BATCH, 9782)?);
        for row in &mut roots {
            for item in &mut row.values {
                item.1 = -1;
            }
        }
        let mut schedule = Schedule::new(&cases, 2, 2, "roots")?;
        let policy = schedule.policy.clone();
        let examples = ValueRoots::new(roots, train, test)?;
        schedule.use_value_roots(examples.clone())?;
        assert_eq!(schedule.policy, policy);
        assert_eq!(schedule.value, policy);
        assert!(
            schedule
                .examples
                .iter()
                .all(|(s, v)| v.of(s.to_move()) == -1.)
        );
        assert_eq!(schedule.source(), "separate");
        let mut tree = Schedule::new(&cases, 2, 2, "tree")?;
        let children = tree.examples[BATCH..].to_vec();
        let draws = tree.value.clone();
        tree.use_value_roots(examples.clone())?;
        assert_eq!(tree.source(), "tree");
        assert_eq!(tree.examples[..BATCH], examples.examples);
        assert_eq!(tree.examples[BATCH..], children);
        assert_eq!(tree.policy, policy);
        assert_eq!(tree.value, draws);
        assert!(schedule.labels(&cases, 0)?.values.is_some());
        assert!(
            Schedule::new(&cases, 2, 2, "children")?
                .use_value_roots(examples)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn value_roots_are_checked_before_fitting_or_importing() -> Result<()> {
        let cases = dataset(6, 417)?;
        let (train, test) = cases.split_at(4);
        let separate = dataset(4, 418)?;
        assert!(ValueRoots::new(histories(&separate[..3]), train, test).is_err());
        assert!(ValueRoots::new(histories(train), train, test).is_err());
        assert!(ValueRoots::new(histories(&separate), train, &separate).is_err());
        let mut rows = histories(&separate);
        rows[0] = rows[1].clone();
        assert!(ValueRoots::new(rows, train, test).is_err());
        let mut rows = histories(&separate);
        rows[2].values[0].1 = 2;
        assert!(ValueRoots::new(rows, train, test).is_err());
        Ok(())
    }
}
