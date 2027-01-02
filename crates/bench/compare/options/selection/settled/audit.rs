//! Independent full execution after the bounded decision has been frozen.

use super::{
    Arm, Demonstration, Limits, Menu, Mode, Result, Score, Skills, Target, View, baseline, present,
    rollout,
};
use arbolearn::{
    rl::{
        Env, Step,
        mdp::{Branch, Mdp},
    },
    rng::Rng,
    utility::Continuation,
};
use std::cell::RefCell;

#[derive(Debug, PartialEq)]
enum Event {
    Reset(View, Rng),
    Act(usize, Step<View>, Rng),
}

#[derive(Clone)]
struct Traced<'a, T> {
    task: T,
    events: &'a RefCell<Vec<Event>>,
}

impl<T: Target> Env for Traced<'_, T> {
    type Observation = View;
    type Action = usize;
    type Reward = f64;
    type Error = T::Error;

    fn reset(&mut self, rng: &mut Rng) -> std::result::Result<View, T::Error> {
        let v = self.task.reset(rng)?;
        self.events
            .borrow_mut()
            .push(Event::Reset(v.clone(), rng.clone()));
        Ok(v)
    }

    fn step_reward_sum(&self) -> Option<Continuation> {
        self.task.step_reward_sum()
    }

    fn step(&mut self, action: &usize, rng: &mut Rng) -> std::result::Result<Step<View>, T::Error> {
        let step = self.task.step(action, rng)?;
        self.events
            .borrow_mut()
            .push(Event::Act(*action, step.clone(), rng.clone()));
        Ok(step)
    }
}

fn same(a: Score, b: Score) {
    assert_eq!((a.steps, a.decisions), (b.steps, b.decisions));
    assert_eq!(a.value.to_bits(), b.value.to_bits());
    assert_eq!(a.raw.to_bits(), b.raw.to_bits());
}

pub(super) fn reference(
    task: &impl Target,
    demos: &[Demonstration<usize>],
    seeds: &[u64],
    menu: &Menu,
    limits: Limits,
    arms: &mut [Arm<'_>],
) -> Result<char> {
    let mut assignment = arms.iter_mut();
    let winner = Skills::discover_validated(
        demos,
        &[4],
        seeds,
        |candidate, indices, gains| -> Result<()> {
            let arm = assignment.next().ok_or("unexpected proposal")?;
            assert_eq!(candidate.entries(), arm.candidate.entries());
            assert_eq!(indices.len(), arm.visits.len());
            let left = RefCell::new(Vec::new());
            let right = RefCell::new(Vec::new());
            let wrap = |events| Traced {
                task: task.clone(),
                events,
            };
            for ((v, &seed), out) in arm.visits.iter_mut().zip(indices).zip(gains) {
                assert_eq!(seed, v.seed);
                left.borrow_mut().clear();
                right.borrow_mut().clear();
                let control = rollout(&wrap(&left), &menu.empty, None, seed)?;
                let trial = rollout(&wrap(&right), candidate, Some(4), seed)?;
                same(v.fallback, control);
                if let Some(old) = v.observed.replace(trial) {
                    same(old, trial);
                }
                if v.entry.is_none() {
                    same(control, trial);
                    assert_eq!(*left.borrow(), *right.borrow());
                }
                for score in [trial, control] {
                    assert!((limits.0..=limits.1).contains(&score.value));
                }
                *out = trial.value - control.value;
                let (lo, hi) = v.limits(Mode::Certified, limits);
                assert!((lo..=hi).contains(out));
            }
            Ok(())
        },
    )?;
    assert!(assignment.next().is_none());
    Ok(if !present(&winner) {
        'u'
    } else if winner.entries() == menu.o.entries() {
        'o'
    } else {
        assert_eq!(winner.entries(), menu.k.entries());
        'k'
    })
}

#[test]
fn checking_only_the_initial_state_can_hide_a_late_start() -> Result<()> {
    let path = Demonstration {
        steps: vec![(1, 0), (2, 0)],
        end: 3,
        gain: 1.,
    };
    let lib = Skills::discover(&[path.clone(), path], [4])?;
    let blank = Skills::discover(&[], [])?;
    let edge = |s, r| vec![Branch::new(1., s, r)];
    let env = Mdp::new(
        0,
        vec![
            vec![edge(1, 0.), vec![]],
            vec![edge(2, 0.), edge(3, 0.)],
            vec![edge(3, 1.), edge(3, 0.)],
            vec![vec![], vec![]],
        ],
    )?;
    let mut changed = false;
    for seed in 0..32 {
        let visit = baseline(&env, &blank, &lib, seed)?;
        assert_eq!(visit.entry, Some(1));
        let trial = rollout(&env, &lib, Some(4), seed)?;
        changed |= trial.value > visit.fallback.value;
    }
    assert!(changed);
    Ok(())
}

#[test]
fn distinct_seeded_fallbacks_can_disagree_without_any_offer() -> Result<()> {
    let end = |r| vec![Branch::new(1., 1, r)];
    let env = Mdp::new(0, vec![vec![end(0.), end(1.)], vec![vec![], vec![]]])?;
    let blank = Skills::discover(&[], [])?;
    let a = baseline(&env, &blank, &blank, 0)?;
    assert!(a.entry.is_none());
    for seed in 1..32 {
        let b = rollout(&env, &blank, None, seed)?;
        if b.value != a.fallback.value {
            return Ok(());
        }
    }
    Err("independent draws never disagreed".into())
}
