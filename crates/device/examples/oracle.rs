//! Read the JSON lines from crates/bench/compare/examples/device_oracle.rs on stdin.
//! This companion to crates/bench/compare/python/device_oracle.py requires neither Python nor JAX.

use arbolearn_device::{Config, Edge, Outcome, Root, RootPolicy, Rule, State, Table, Transform};
use serde::Deserialize;
use std::io::BufRead;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Values = [f64; 3];
type Mask = [bool; 4];

#[derive(Deserialize)]
struct Input {
    player: usize,
    chance: bool,
    value: Values,
    legal: Mask,
    priors: [f64; 4],
    child: [usize; 4],
    reward: [Values; 4],
    discount: [f64; 4],
}

impl Input {
    fn state(&self, stochastic: bool) -> State {
        let actions = self
            .legal
            .iter()
            .zip(self.priors)
            .zip(self.child)
            .zip(self.reward)
            .zip(self.discount)
            .map(|((((&legal, prior), child), reward), discount)| {
                legal.then(|| Edge {
                    prior,
                    child,
                    reward: reward.to_vec(),
                    discount,
                })
            })
            .collect();
        State {
            player: self.player,
            chance: stochastic && self.chance,
            value: self.value.to_vec(),
            actions,
        }
    }
}

#[derive(Deserialize)]
struct Fixture {
    version: u32,
    states: Vec<Input>,
    row_budgets: Vec<u32>,
    exclude: Vec<Mask>,
}

#[derive(Deserialize)]
struct Expected {
    action: i32,
    visits: [u32; 4],
    improved: [f64; 4],
    value: Values,
    policy_value: Option<Values>,
    qvalues: [Values; 4],
}

#[derive(Deserialize, Debug)]
struct Options {
    budget: u32,
    candidates: Option<u32>,
    rule: String,
    transform: String,
}

#[derive(Deserialize)]
struct Case {
    stochastic: bool,
    variable: bool,
    masked: bool,
    options: Options,
    results: Vec<Expected>,
}

impl Case {
    fn config(&self) -> Result<Config> {
        let rule = match self.options.rule.as_str() {
            "tracking" => Rule::Tracking,
            "puct" => Rule::Puct { c: 1.25, fpu: 0.2 },
            "uct" => Rule::Uct { c: 2.0 },
            _ => return Err("unknown rule".into()),
        };
        let root = self.options.candidates.map(RootPolicy::from_candidates);
        let transform = match self.options.transform.as_str() {
            "gumbel" => Transform::Gumbel,
            "standardized" => Transform::Standardized,
            _ => return Err("unknown transform".into()),
        };
        Ok(Config {
            budget: self.options.budget,
            rule,
            root,
            transform,
            ..Default::default()
        })
    }
}

fn matches_values(expected: &[f64], actual: &[f64]) -> bool {
    expected.len() == actual.len()
        && expected
            .iter()
            .zip(actual)
            .all(|(a, b)| a.is_finite() && b.is_finite() && (a - b).abs() <= 2e-6)
}

impl Expected {
    // Compute missing action values from the visited edges and the policy reference.
    fn completed(&self, input: &Input, exclude: Mask, uniform: bool) -> Vec<f64> {
        let mut n = 0;
        let mut mass = 0.0;
        let mut sum = [0.0; 3];
        for ((count, prior), q) in self.visits.into_iter().zip(input.priors).zip(self.qvalues) {
            if count > 0 {
                n += count;
                let prior = if uniform { 1. } else { prior };
                mass += prior;
                for (acc, v) in sum.iter_mut().zip(q) {
                    *acc += prior * v;
                }
            }
        }
        let mut missing = input.value;
        if mass > 0.0 {
            for (v, weighted) in missing.iter_mut().zip(sum) {
                *v = (*v + f64::from(n) * weighted / mass) / (1.0 + f64::from(n));
            }
        }
        self.qvalues
            .iter()
            .zip(input.legal)
            .zip(exclude)
            .zip(self.visits)
            .flat_map(|(((&q, legal), blocked), count)| {
                if !legal || blocked {
                    [0.0; 3]
                } else if count > 0 {
                    q
                } else {
                    missing
                }
            })
            .collect()
    }

    fn check(&self, actual: &Outcome, input: &Input, exclude: Mask, uniform: bool) -> Result<()> {
        if actual.action.map_or(-1, |i| i as i32) != self.action || actual.visits != self.visits {
            return Err(format!(
                "expected action {} visits {:?}, got {:?} {:?}",
                self.action, self.visits, actual.action, actual.visits
            )
            .into());
        }
        let q = self.completed(input, exclude, uniform);
        let got = actual.qvalues.iter().flatten().copied().collect::<Vec<_>>();
        for (name, want, values) in [
            ("improved", self.improved.as_slice(), &actual.improved),
            ("value", self.value.as_slice(), &actual.value),
            (
                "policy_value",
                self.policy_value
                    .as_ref()
                    .unwrap_or(&input.value)
                    .as_slice(),
                &actual.policy_value,
            ),
            ("qvalues", q.as_slice(), &got),
        ] {
            if !matches_values(want, values) {
                return Err(format!("{name} expected {want:?}, got {values:?}").into());
            }
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let mut lines = std::io::stdin().lock().lines();
    let fixture: Fixture = serde_json::from_str(&lines.next().ok_or("missing reference")??)?;
    let n = fixture.states.len();
    if fixture.version != 3
        || n != 48
        || fixture.row_budgets.len() != n
        || fixture.exclude.len() != n
    {
        return Err("expected the version 3 reference".into());
    }
    let mut count = 0;
    for line in lines {
        let case: Case = serde_json::from_str(&line?)?;
        if case.results.len() != n {
            return Err("missing reference rows".into());
        }
        let states = fixture
            .states
            .iter()
            .map(|s| s.state(case.stochastic))
            .collect::<Vec<_>>();
        let table = Table::new(&states)?;
        let masks = fixture
            .exclude
            .iter()
            .map(|&m| if case.masked { m } else { [false; 4] });
        let roots = fixture
            .row_budgets
            .iter()
            .zip(masks.clone())
            .enumerate()
            .map(|(state, (&budget, mask))| Root {
                state,
                seed: None,
                budget: case.variable.then_some(budget),
                exclude: mask
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &v)| v.then_some(i))
                    .collect(),
            })
            .collect::<Vec<_>>();
        #[cfg(feature = "cuda")]
        let table = table.cuda(0);
        let results = table.search(&roots, case.config()?)?;
        if results.len() != n {
            return Err("missing search rows".into());
        }
        for (i, (((actual, expected), input), mask)) in results
            .iter()
            .zip(&case.results)
            .zip(&fixture.states)
            .zip(masks)
            .enumerate()
        {
            let uniform = case.options.rule == "uct"
                && case.options.candidates == Some(0)
                && !(case.stochastic && input.chance);
            expected
                .check(actual, input, mask, uniform)
                .map_err(|msg| format!("case {} {:?}, row {i}: {msg}", count / n, case.options))?;
            count += 1;
        }
    }
    if count != 5760 {
        return Err(format!("incomplete reference with {count} rows").into());
    }
    println!(
        "{count} searches matched ModelSearch on {}",
        if cfg!(feature = "cuda") {
            "CUDA"
        } else {
            "CPU"
        }
    );
    Ok(())
}

#[test]
fn reference_comparisons_require_matching_finite_coordinates() {
    assert!(matches_values(&[0.], &[2e-6]));
    assert!(!matches_values(&[0.], &[2e-6_f64.next_up()]));
    assert!(!matches_values(&[0.], &[0., 0.]));
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(!matches_values(&[0.], &[x]));
        assert!(!matches_values(&[x], &[0.]));
        assert!(!matches_values(&[x], &[x]));
    }
}
