//! Only frozen recommendations enter the target scorer.

use super::{Branch, GAMMA, LIMIT, Mdp, Plan, Result, Skills, Target, View, oracle};
use arbolearn::{
    rl::{End, Env, options::Options},
    rng::Rng,
    utility::Backup,
};
use std::num::NonZeroUsize;

#[derive(Default)]
pub(super) struct Score {
    pub(super) value: f64,
    pub(super) raw: f64,
    pub(super) steps: f64,
    pub(super) decisions: f64,
    pub(super) selections: f64,
}

#[derive(Clone, Copy, Default)]
struct Pick {
    primitive: usize,
    continued: bool,
    selected: bool,
}

pub(super) struct Frozen<'a> {
    pub(super) skill: &'a Skills<usize>,
    pub(super) plan: &'a Plan,
    pub(super) commit: bool,
}

impl Frozen<'_> {
    fn pick(&self, view: &View, active: bool) -> Result<Pick> {
        if active && let Some(a) = oracle::primitive(self.skill, view, true)? {
            return Ok(Pick {
                primitive: a,
                continued: true,
                selected: false,
            });
        }
        let slot = self.plan.slot(view.state)?;
        if view.actions.contains(&slot) {
            return Ok(Pick {
                primitive: slot,
                ..Pick::default()
            });
        }
        if self.skill.entries().first().map(|s| s.id) != Some(slot) {
            return Err("unknown option".into());
        }
        Ok(Pick {
            primitive: oracle::primitive(self.skill, view, false)?.ok_or("invalid initiation")?,
            continued: false,
            selected: true,
        })
    }

    // A single running bit suffices because the invocation cap equals the
    // whole episode horizon. Every transition here consumes one real step.
    pub(super) fn exact(&self, task: &Mdp, map: fn(View) -> View) -> Result<Score> {
        let mut rows = Vec::new();
        let mut picks = Vec::new();
        let mut policy = Vec::new();
        for s in 0..task.states() {
            let legal = task.legal(s).ok_or("missing state")?;
            let view = map(View::new(s, legal));
            for active in [false, true] {
                if legal.is_empty() {
                    rows.push(vec![Vec::new()]);
                    policy.push(None);
                    picks.push(Pick::default());
                    continue;
                }
                let pick = self.pick(&view, active)?;
                let a = view
                    .actions
                    .iter()
                    .zip(legal)
                    .find_map(|(&k, &a)| (k == pick.primitive).then_some(a))
                    .ok_or("invalid primitive")?;
                let running = self.commit && (pick.continued || pick.selected);
                let law = task.outcomes(s, a).ok_or("missing primitive")?;
                rows.push(vec![
                    law.iter()
                        .map(|b| Branch {
                            next: 2 * b.next + usize::from(running),
                            ..*b
                        })
                        .collect(),
                ]);
                picks.push(pick);
                policy.push(Some(0));
            }
        }
        let product = Mdp::new(2 * task.start(), rows)?;
        let values = product.evaluate_policy(&policy, GAMMA, LIMIT)?;
        let value = *values.get(product.start()).ok_or("bad reset")?;
        let mut score = Score {
            value,
            ..Score::default()
        };
        // Raw score and the two clocks count undiscounted occupancy.
        let mut mass = vec![0.; product.states()];
        *mass.get_mut(product.start()).ok_or("no start")? = 1.;
        let mut next = mass.clone();
        for _ in 0..LIMIT {
            next.fill(0.);
            for (s, (&p, pick)) in mass.iter().zip(&picks).enumerate() {
                if p == 0. {
                    continue;
                }
                let Some(outcomes) = product.outcomes(s, 0) else {
                    continue;
                };
                score.steps += p;
                score.decisions += p * f64::from(!pick.continued);
                score.selections += p * f64::from(pick.selected);
                for b in outcomes {
                    let q = p * b.probability;
                    *next.get_mut(b.next).ok_or("missing endpoint")? += q;
                    score.raw += q * b.reward;
                }
            }
            std::mem::swap(&mut next, &mut mass);
        }
        Ok(score)
    }

    // Compare real, unwrapped primitive execution to OptionEnv with the
    // same dynamics stream. Neither rollout is evidence for policy choice.
    pub(super) fn check(&self, task: &impl Target, seed: u64) -> Result<usize> {
        let bound = NonZeroUsize::new(LIMIT).ok_or("empty horizon")?;
        let mut env = Options::new(self.skill, GAMMA, bound)?
            .environment(task.clone(), seed)
            .with_primitive_limit(bound);
        let mut flat = task.clone();
        let mut a = Rng::new(seed);
        let mut b = a.clone();
        let mut view = flat.reset(&mut b).map_err(|e| format!("{e:?}"))?;
        let mut menu = env.reset(&mut a)?;
        let mut elapsed = 0;
        loop {
            assert_eq!(view.state, menu.state);
            let first = self.pick(&view, false)?;
            let slot = if self.commit {
                self.plan.slot(view.state)?
            } else {
                first.primitive
            };
            if !menu.actions.contains(&slot) {
                return Err("slot absent at execution".into());
            }
            let row = env.step(&slot, &mut a)?;
            let info = env.last().ok_or("missing execution record")?;
            let mut raw = 0.;
            let mut edge = Backup {
                reward: 0.,
                discount: 1.,
            };
            let mut end = End::Continuing;
            for t in 0..info.duration.get() {
                let pick = self.pick(&view, t != 0)?;
                assert_eq!(pick.continued, t != 0);
                let step = flat
                    .step(&pick.primitive, &mut b)
                    .map_err(|e| format!("{e:?}"))?;
                raw += step.reward;
                edge = edge.then(step.backup(GAMMA));
                view = step.observation;
                elapsed += 1;
                end = if elapsed == LIMIT && !step.end.done() {
                    End::Truncated
                } else {
                    step.end
                };
                assert!(elapsed <= LIMIT && (!end.done() || t + 1 == info.duration.get()));
            }
            assert_eq!((row.end, row.observation.state), (end, view.state));
            assert_eq!(env.elapsed(), elapsed);
            assert_eq!(a, b);
            assert_eq!(info.reward_sum, raw);
            let actual = row.backup(GAMMA);
            assert!((actual.reward - edge.reward).abs() <= 1e-10 * (1. + raw.abs()));
            assert!((actual.discount - edge.discount).abs() <= 1e-12);
            if end.done() {
                return Ok(elapsed);
            }
            if self.commit && first.selected {
                assert!(oracle::primitive(self.skill, &view, true)?.is_none());
            } else {
                assert_eq!(info.duration.get(), 1);
            }
            menu = row.observation;
        }
    }
}
