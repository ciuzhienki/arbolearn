use super::*;
use crate::rl::{
    Step, Transition,
    control::QTable,
    reanalyze,
    returns::{TraceConfig, reanalyze_returns, reanalyze_vtrace},
};
use crate::root::Rule;
use crate::root::Selection;

#[test]
fn mixed_table_actions_use_the_probability_of_the_move_that_reached_the_environment() {
    let mut q = QTable::default();
    q.set(0, 2, 4.).unwrap();
    q.set(0, 0, 4.).unwrap();
    let obs = Discrete::new(0, [2, 0, 1]);
    let explore = EpsilonGreedy::new(0.375).unwrap();
    for rule in [
        Rule::GREEDY,
        Rule::Argmax,
        Rule::EpsilonGreedy(0.25),
        Rule::Boltzmann(0.75),
        Rule::Visits,
        Rule::Elite(2),
    ] {
        let mut actor = Collector::new(q.policy(rule)).with_exploration(explore);
        let mut seen = [false; 3];
        for (i, row) in reanalyze(&mut actor, (0..96).map(|i| (i, &obs)))
            .unwrap()
            .into_iter()
            .enumerate()
        {
            seen[row.action] = true;
            assert_eq!(row, actor.act(&obs, &mut Rng::new(i as u64)).unwrap());
            let p = q
                .action_estimate(&obs, &row.action, rule)
                .unwrap()
                .probability;
            assert_eq!(row.info.probability, 0.625 * p + 0.125);
        }
        assert!(seen.into_iter().all(|v| v));
        let d = actor.policy.act(&obs, &mut Rng::new(7)).unwrap();
        assert_eq!(actor.policy.action_probability(&obs, &d, &9), Some(0.));
    }
}

#[test]
fn frozen_and_exact_policies_keep_their_conditional_distribution_under_exploration() {
    use crate::rl::{control::FrozenPolicy, mdp::Solution};
    let policy = [0.25, 0., 0.75];
    let obs = Discrete::new(0, [2, 0, 1]);
    let explore = EpsilonGreedy::new(0.375).unwrap();
    let solution = Solution {
        actions: vec![Some(2)],
        values: vec![8.],
        sweeps: 1,
        residual: 0.,
    };
    let mut exact = Collector::new(solution).with_exploration(explore);
    for selection in [Selection::Sample, Selection::Mode] {
        let frozen = FrozenPolicy::from_columns(3, &policy, [8.])
            .unwrap()
            .with_selection(selection);
        let mut actor = Collector::new(frozen).with_exploration(explore);
        let seeds = || (0..64).map(|s| (s, &obs));
        let rows = reanalyze(&mut actor, seeds()).unwrap();
        for (row, solved) in rows
            .into_iter()
            .zip(reanalyze(&mut exact, seeds()).unwrap())
        {
            let mass = match selection {
                Selection::Mode => {
                    assert_eq!(row.action, solved.action);
                    assert_eq!(row.info.probability, solved.info.probability);
                    f64::from(solved.action == 2)
                }
                Selection::Sample => policy[row.action],
            };
            assert_eq!(row.info.targets.value, 8.);
            assert_eq!(row.info.probability, 0.625 * mass + 0.125);
        }
        let d = actor.policy.act(&obs, &mut Rng::new(12)).unwrap();
        assert_eq!(actor.policy.action_probability(&obs, &d, &10), Some(0.));
    }
}

#[test]
fn latent_actions_preserve_legal_order_and_leave_the_critic_unchanged() {
    use crate::rl::latent::{Greedy, Prior, Shape, Weights};
    let shape = Shape::new(1, 2, 3).unwrap();
    let weights = Weights::new(shape, vec![0.; shape.parameters()]).unwrap();
    let obs = Discrete::new(weights.encode(&[1.], None).unwrap(), [2, 0]);
    let explore = EpsilonGreedy::new(0.5).unwrap();
    let mut mode = Collector::new(Greedy).with_exploration(explore);
    let mut sample = Collector::new(Prior).with_exploration(explore);
    let seeds = || (0..64).map(|s| (s, &obs));
    for (i, d) in reanalyze(&mut mode, seeds())
        .unwrap()
        .into_iter()
        .enumerate()
    {
        assert_eq!(d.info.probability, if d.action == 2 { 0.75 } else { 0.25 });
        assert_eq!(d, mode.act(&obs, &mut Rng::new(i as u64)).unwrap());
    }
    for d in reanalyze(&mut sample, seeds()).unwrap() {
        assert_eq!(d.info.probability, 0.5);
        assert_eq!(d.info.targets.value, 0.);
    }
    let d = sample.policy.act(&obs, &mut Rng::new(3)).unwrap();
    for a in 0..4 {
        let p = if a == 0 || a == 2 { 0.5 } else { 0. };
        assert_eq!(sample.policy.action_probability(&obs, &d, &a), Some(p));
    }
}

#[test]
fn exploration_preserves_labels_and_supplies_both_off_policy_ratios() {
    let mut q = QTable::default();
    q.set(1, 'a', 7.).unwrap();
    let source = ValuePolicy::new(&q, Rule::GREEDY);
    let mut actor = Collector::new(source).with_exploration(EpsilonGreedy::new(0.5).unwrap());
    let first = Discrete::new(0, ['a']);
    let next = Discrete::new(1, ['b', 'a']);
    let batch = reanalyze(&mut actor, (0..64).map(|seed| (seed, &next))).unwrap();
    let mut seen = [false; 2];
    let target = QTable::default();
    let mut teacher = target.policy(EpsilonGreedy::UNIFORM);
    for (seed, d) in batch.into_iter().enumerate() {
        assert_eq!(d, actor.act(&next, &mut Rng::new(seed as u64)).unwrap());
        assert_eq!(d.info.targets.policy, [('b', 0.), ('a', 1.)]);
        assert_eq!(d.info.targets.value, Some(7.));
        let preferred = d.action == 'a';
        seen[usize::from(preferred)] = true;
        assert_eq!(d.info.probability, if preferred { 0.75 } else { 0.25 });
        let start = actor.act(&first, &mut Rng::new(21)).unwrap();
        assert_eq!(start.info.probability, 1.);
        let rows = [
            Transition {
                observation: first.clone(),
                action: start.action,
                info: start.info,
                next: Step::new(next.clone(), 1.),
            },
            Transition {
                observation: next.clone(),
                action: d.action,
                info: d.info,
                next: Step::terminal(Discrete::new(2, []), 3.),
            },
        ];
        // The target has zero values. On the second action the clipped ratio is either 2/3 or one.
        let corrected = if preferred { 2. } else { 3. };
        let config = TraceConfig::default();
        let actions =
            reanalyze_returns(&rows, &mut teacher, config, |r| Some(r.probability)).unwrap();
        assert_eq!(actions, [1. + corrected, 3.]);
        let states = reanalyze_vtrace(&rows, &mut teacher, config, |r| r.probability).unwrap();
        assert_eq!(states[0].target, 1. + corrected);
        assert_eq!(states[1].target, corrected);
    }
    assert_eq!(seen, [true, true]);
}

#[test]
fn recording_does_not_resample_and_exploration_respects_masks() {
    let mut q = QTable::default();
    q.set(1, 4, 3.).unwrap();
    q.set(1, 1, 90.).unwrap();
    let source = ValuePolicy::new(&q, Rule::EpsilonGreedy(0.5));
    let obs = Discrete::new(1, [4, 3]);
    for seed in 0..24 {
        let mut rng = Rng::new(seed);
        let mut stream = rng.clone();
        let mut plain = source;
        let choice = plain.act(&obs, &mut rng).unwrap();
        let d = Collector::new(source).act(&obs, &mut stream).unwrap();
        assert_eq!(choice.action, d.action);
        assert_eq!(choice.info, d.info.targets);
        assert_eq!(rng, stream);
        let p = if choice.action == 4 { 0.75 } else { 0.25 };
        assert!((d.info.probability - p).abs() < 1e-15);
        let mut recorded = Collector::new(source).with_exploration(EpsilonGreedy::GREEDY);
        let mut copy = Rng::new(seed);
        assert_eq!(d, recorded.act(&obs, &mut copy).unwrap());
        assert_eq!(rng, copy);
        let mut uniform = Collector::new(source).with_exploration(EpsilonGreedy::UNIFORM);
        let other = uniform.act(&obs, &mut rng).unwrap();
        assert!(obs.actions.contains(&other.action));
        assert_eq!(other.info.probability, 0.5);
        assert_eq!(other.info.targets, d.info.targets);
    }
}

#[derive(Default)]
struct Broken {
    probability: Option<f64>,
    resets: usize,
    fail: bool,
}

type View = Discrete<(), usize>;

impl ActionProbability<View, usize, ()> for Broken {
    fn action_probability(&self, _: &View, _: &Decision<usize>, _: &usize) -> Option<f64> {
        self.probability
    }
}
impl Policy<View> for Broken {
    type Action = usize;
    type Info = ();
    type Error = ();
    fn reset(&mut self) {
        self.resets += 1;
    }
    fn act(&mut self, _: &View, _: &mut Rng) -> Result<Decision<usize>, ()> {
        if self.fail {
            Err(())
        } else {
            Ok(Decision::new(0))
        }
    }
}
impl BatchPolicy<View> for Broken {
    type Action = usize;
    type Info = ();
    type Error = ();
    fn act_batch(&mut self, _: &mut [BatchInput<View>]) -> Result<Vec<Decision<usize>>, ()> {
        Ok(Vec::new())
    }
}

#[test]
fn exploration_cannot_hide_zero_mass_on_a_retained_draw() {
    let obs = View::new((), [0, 1]);
    let explore = EpsilonGreedy::new(0.5).unwrap();
    let mut actor = Collector::new(Broken {
        probability: Some(0.),
        ..Broken::default()
    })
    .with_exploration(explore);
    // The inner actor always proposes zero without advancing the stream.
    let seed = (0..64)
        .find(|&s| !Rng::new(s).bernoulli(explore.epsilon()))
        .unwrap();
    assert_eq!(
        actor.act(&obs, &mut Rng::new(seed)),
        Err(CollectionError::Invalid(Error::InvalidProbability))
    );
}

#[test]
fn invalid_rows_cannot_reach_replay() {
    let mut policy = Collector::new(Broken::default()).with_exploration(EpsilonGreedy::GREEDY);
    let mut rng = Rng::new(77);
    policy.reset();
    assert_eq!(policy.policy.resets, 1);
    let obs = Discrete::new((), [0, 1]);
    for probability in [None, Some(-1.), Some(0.), Some(2.), Some(f64::NAN)] {
        policy.policy.probability = probability;
        assert_eq!(
            policy.act(&obs, &mut rng),
            Err(CollectionError::Invalid(Error::InvalidProbability))
        );
    }
    for (actions, error) in [
        (vec![], Error::NoActions),
        (vec![2, 2], Error::DuplicateAction),
        (vec![1, 2], Error::IllegalAction),
    ] {
        assert_eq!(
            policy.act(&Discrete::new((), actions), &mut rng),
            Err(CollectionError::Invalid(error))
        );
    }
    policy.policy.fail = true;
    assert_eq!(policy.act(&obs, &mut rng), Err(CollectionError::Policy(())));
    let error = reanalyze(&mut policy, [(0, &obs)]).unwrap_err();
    assert!(matches!(
        error,
        crate::rl::BatchError::Policy(CollectionError::Count {
            expected: 1,
            received: 0
        })
    ));
    assert_eq!(rng, Rng::new(77));
    let e = EpsilonGreedy::new(f64::from_bits(1)).unwrap();
    let mut tiny = Collector::new(Broken {
        probability: Some(1.),
        ..Broken::default()
    })
    .with_exploration(e);
    assert_eq!(
        tiny.act(&obs, &mut rng),
        Err(CollectionError::Invalid(Error::InvalidProbability))
    );
    tiny.policy.fail = true;
    assert_eq!(
        tiny.act(&obs, &mut rng),
        Err(CollectionError::Invalid(Error::InvalidProbability))
    );
    assert_eq!(rng, Rng::new(77));
}

// A failed later row must undo both the policy draw and the collector's
// exploration draw on earlier lanes. A policy can also fail after a swap.
#[derive(Clone, Copy, Default)]
struct Trial {
    swap: bool,
    fail: bool,
    invalid: bool,
}

type Probe = Discrete<u32, usize>;

impl ActionProbability<Probe, usize, ()> for Trial {
    fn action_probability(&self, obs: &Probe, _: &Decision<usize>, action: &usize) -> Option<f64> {
        if self.invalid && obs.state == 1 {
            None
        } else {
            Some(f64::from(*action == 0))
        }
    }
}

impl Policy<Probe> for Trial {
    type Action = usize;
    type Info = ();
    type Error = ();

    fn act(&mut self, _: &Probe, rng: &mut Rng) -> Result<Decision<usize>, ()> {
        rng.next_u64();
        if self.fail {
            Err(())
        } else {
            Ok(Decision::new(0))
        }
    }
}

impl BatchPolicy<Probe> for Trial {
    type Action = usize;
    type Info = ();
    type Error = ();

    fn act_batch(&mut self, inputs: &mut [BatchInput<Probe>]) -> Result<Vec<Decision<usize>>, ()> {
        if self.swap {
            inputs.rotate_left(1);
        }
        inputs
            .iter_mut()
            .map(|row| {
                let (obs, rng) = row.parts();
                self.act(obs, rng)
            })
            .collect()
    }
}

#[test]
fn scalar_and_batched_collection_only_commit_complete_results() {
    let bad = Probe::new(1, [0, 1]);
    let good = Probe::new(0, [0, 1]);
    let make = |policy| Collector::new(policy).with_exploration(EpsilonGreedy::new(0.5).unwrap());
    for fail in [false, true] {
        let mut collector = make(Trial {
            fail,
            invalid: true,
            swap: false,
        });
        let reason = if fail {
            CollectionError::Policy(())
        } else {
            CollectionError::Invalid(Error::InvalidProbability)
        };
        let mut rng = Rng::new(92);
        assert_eq!(collector.act(&bad, &mut rng), Err(reason));
        assert_eq!(rng, Rng::new(92));

        for lanes in [vec![(92, &bad)], vec![(73, &good), (92, &bad)]] {
            let mut batch = BatchInput::for_reanalysis(lanes.iter().copied());
            assert_eq!(collector.act_batch(&mut batch), Err(reason));
            for (row, &(seed, _)) in batch.iter_mut().zip(&lanes) {
                assert_eq!(*row.parts().1, Rng::new(seed));
            }
            let mut retry = make(Trial::default());
            let expected = retry
                .act_batch(&mut BatchInput::for_reanalysis(lanes.iter().copied()))
                .unwrap();
            assert_eq!(retry.act_batch(&mut batch).unwrap(), expected);
            for (row, &(seed, obs)) in batch.iter_mut().zip(&lanes) {
                let mut rng = Rng::new(seed);
                retry.act(obs, &mut rng).unwrap();
                assert_eq!(*row.parts().1, rng);
            }
        }
    }
}

#[test]
fn collection_and_guard_restore_noncanonical_lane_order_before_retry() {
    use crate::rl::control::Guarded;
    let rows = [
        Probe::new(0, [0, 1]),
        Probe::new(1, [0, 1]),
        Probe::new(2, [1, 0]),
    ];
    let mut inputs =
        BatchInput::for_reanalysis(rows.iter().map(|obs| (10 + u64::from(obs.state), obs)));
    inputs.rotate_right(1);
    let check = |inputs: &mut [BatchInput<Probe>]| {
        for (row, index) in inputs.iter_mut().zip([2u32, 0, 1]) {
            assert_eq!(row.lane(), index as usize);
            assert_eq!(row.observation().state, index);
            assert_eq!(*row.parts().1, Rng::new(10 + u64::from(index)));
        }
    };
    for fail in [false, true] {
        let inner = Trial {
            swap: true,
            fail,
            invalid: false,
        };
        let mut collector = Collector::new(inner);
        assert_eq!(
            collector.act_batch(&mut inputs),
            Err(CollectionError::Order)
        );
        check(&mut inputs);
        let mut guard = Guarded::new(inner, |obs: &Probe, action: &usize| {
            (f64::from(*action == obs.state as usize % 2), (0., 1.))
        });
        assert_eq!(guard.act_batch(&mut inputs), Err(CollectionError::Order));
        check(&mut inputs);
    }
}
