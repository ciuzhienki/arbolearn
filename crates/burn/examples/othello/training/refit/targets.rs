//! Independent policy and value supervision for the same decision.
//! Only the training roots can change. The evaluation labels, child samples and recorded action always retain their original meaning.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PolicyLabel {
    rule: Rule,
    optimality: f64,
}

impl From<Rule> for PolicyLabel {
    fn from(rule: Rule) -> Self {
        Self {
            rule,
            optimality: 0.,
        }
    }
}

impl PolicyLabel {
    pub(super) fn new(rule: Option<Rule>, optimality: Option<f64>) -> Result<Option<Self>> {
        if let Some(weight) = optimality
            && (!(0.0..=1.).contains(&weight) || !matches!(rule, Some(Rule::Boltzmann(_))))
        {
            return Err("--target-optimality expects a fraction and --target-temperature".into());
        }
        Ok(rule.map(|rule| Self {
            rule,
            optimality: optimality.unwrap_or(0.),
        }))
    }

    pub(super) fn targets(self, case: &Case) -> Result<TrainingTargets<Move, ZeroSum>> {
        use arbolearn::root::{Branch, BranchRule};
        // Score in the mover's units. Evaluate the resulting policy on the original payoffs, in fixed coordinates even after a pass.
        let player = case.root.state.to_move();
        let sign = if player == 0 { 1. } else { -1. };
        let branches = case
            .outcomes
            .iter()
            .map(|&(a, v)| Branch::new(a, ZeroSum(sign * f64::from(v))));
        if self.optimality == 0. {
            return Ok(self.rule.targets(player, branches)?);
        }
        let branches = branches.collect::<Vec<_>>();
        let scores = case
            .outcomes
            .iter()
            .map(|&(_, v)| {
                let hit = if v == case.best { 1. } else { -1. };
                let value = f64::from(v);
                value + self.optimality * (hit - value)
            })
            .collect::<Vec<_>>();
        let mut policy = vec![0.; branches.len()];
        let (value, _) = BranchRule::from(self.rule).write_ranked(
            player,
            &branches,
            &scores,
            None,
            &mut policy,
        )?;
        Ok(TrainingTargets {
            policy: branches
                .into_iter()
                .map(|branch| branch.action)
                .zip(policy)
                .collect(),
            value: Some(value),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum RootLabel {
    Optimal,
    Policy,
    Uniform,
    Fixed(Rule),
}

pub(super) fn parse_rule(key: &str, arg: &str) -> Result<Rule> {
    let x = arg.parse::<f64>()?;
    let rule = if key.ends_with("-epsilon") {
        Rule::EpsilonGreedy(x)
    } else {
        Rule::Boltzmann(x)
    };
    rule.check_parameters()?;
    Ok(rule)
}

impl RootLabel {
    pub(super) fn parse(name: &str) -> Result<Self> {
        match name {
            "optimal" => Ok(Self::Optimal),
            "policy" => Ok(Self::Policy),
            "uniform" => Ok(Self::Uniform),
            _ => Err("expected optimal, policy or uniform root value target".into()),
        }
    }

    fn target(self, policy: PolicyLabel) -> PolicyLabel {
        match self {
            Self::Optimal => Rule::GREEDY.into(),
            Self::Policy => policy,
            Self::Fixed(rule) => rule.into(),
            Self::Uniform => Rule::EpsilonGreedy(1.).into(),
        }
    }
}

// Both the fit and the independent derivative check must reconstruct exactly the same objective without any implicit optimizer changes.
#[derive(Default)]
pub(super) struct Arguments {
    policy: Option<Rule>,
    optimality: Option<f64>,
    root_label: Option<RootLabel>,
    weight: Option<f32>,
    balance: Option<f64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Objective {
    pub(super) policy: Option<PolicyLabel>,
    pub(super) root_label: Option<RootLabel>,
    pub(super) weight: Option<f32>,
    pub(super) balance: Option<f64>,
}

impl Arguments {
    pub(super) fn set(&mut self, key: &str, arg: &str) -> Result<()> {
        match key {
            "--target-epsilon" | "--target-temperature" if self.policy.is_none() => {
                self.policy = Some(parse_rule(key, arg)?);
            }
            "--target-optimality" if self.optimality.is_none() => {
                self.optimality = Some(arg.parse()?);
            }
            "--root-value-balance" if self.balance.is_none() => {
                self.balance = Some(balance::strength(arg)?);
            }
            "--root-value-temperature" | "--root-value-epsilon" if self.root_label.is_none() => {
                self.root_label = Some(RootLabel::Fixed(parse_rule(key, arg)?));
            }
            "--root-value-target" if self.root_label.is_none() => {
                self.root_label = Some(RootLabel::parse(arg)?);
            }
            "--root-value-weight" if self.weight.is_none() => {
                let w = arg.parse::<f32>()?;
                if !(w > 0. && w < 1.) {
                    return Err("root value weight must lie strictly between zero and one".into());
                }
                self.weight = Some(w);
            }
            _ => return Err(format!("unknown or repeated target option {key}").into()),
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<Objective> {
        if self.balance.is_some() && self.weight.is_none() {
            return Err("--root-value-balance requires --root-value-weight".into());
        }
        Ok(Objective {
            policy: PolicyLabel::new(self.policy, self.optimality)?,
            root_label: self.root_label,
            weight: self.weight,
            balance: self.balance,
        })
    }
}

impl Inputs {
    pub(super) fn relabel(&mut self, options: Objective) -> Result<()> {
        // With one input per row the critic already trains on the root.
        // With two inputs, a root target needs an explicit mixing weight.
        let paired =
            self.schedule.sampling != Sampling::Roots || self.schedule.value_positions.is_some();
        if !paired && options.weight.is_some() {
            return Err("root weighting requires separate value examples".into());
        }
        if paired && options.root_label.is_some() && options.weight.is_none() {
            return Err("a separate critic needs --root-value-weight for a root target".into());
        }
        let policy = options.policy.unwrap_or_else(|| Rule::GREEDY.into());
        if options.policy.is_some() {
            self.policy_targets(policy)?;
            eprintln!("training_policy={:?}", policy.rule);
            if policy.optimality > 0. {
                eprintln!("target_optimality={}", policy.optimality);
            }
        }
        if let Some(label) = options.root_label {
            self.root_targets(label, policy)?;
            eprintln!("root_value_target={label:?}");
        }
        if let (Some(amount), Some(w)) = (options.balance, options.weight) {
            let target = options
                .root_label
                .unwrap_or(RootLabel::Optimal)
                .target(policy);
            self.balance(f64::from(w), amount, target)?;
        }
        Ok(())
    }

    pub(super) fn root_targets(&mut self, label: RootLabel, policy: PolicyLabel) -> Result<()> {
        let target = label.target(policy);
        for case in &mut self.record.training {
            case.target.info.value = target.targets(case)?.value;
        }
        Ok(())
    }

    // Change only the training policy. The action, solved value, child labels and all held-out outcomes keep their original meaning.
    pub(super) fn policy_targets(&mut self, target: PolicyLabel) -> Result<()> {
        for case in &mut self.record.training {
            let mut policy = target.targets(case)?.policy;
            policy.retain(|&(_, p)| p > 0.);
            case.target.info.policy = policy;
        }
        Ok(())
    }

    // Use the actual sampled rows in the final batches. A view permutes the actions and therefore leaves the target entropy unchanged.
    pub(super) fn policy_entropy(&self, count: usize) -> Result<f64> {
        let batches = &self.schedule.policy;
        if count == 0 || count > batches.len() {
            return Err("invalid policy entropy window".into());
        }
        let mut sum = 0.;
        for &i in batches.iter().rev().take(count).flatten() {
            let case = self.record.training.get(i).ok_or("invalid policy row")?;
            for &(_, p) in &case.target.info.policy {
                if p > 0. {
                    sum -= p * p.ln();
                }
            }
        }
        Ok(sum / count as f64 / BATCH as f64)
    }
}
