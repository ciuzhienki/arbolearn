use super::*;
use crate::rl::{
    control::{Collector, FrozenPolicy, QTable},
    reanalyze,
};
use crate::root::Rule;

type View = Discrete<usize, usize>;

fn baseline(_: &View, action: &usize) -> Evidence {
    match action {
        0 => (1., (1., 1.)),
        1 => (0., (2., 3.)),
        _ => (0., (0., 4.)),
    }
}

#[test]
fn scalar_and_batch_record_the_partial_transfer_and_keep_the_proposal() {
    let policy = FrozenPolicy::from_columns(3, &[0., 0.25, 0.75], [0.])
        .unwrap()
        .with_selection(Selection::Sample);
    let mut actor = Collector::new(Guarded::new(policy, baseline));
    let obs = View::new(0, [2, 0, 1]);
    let rows = reanalyze(&mut actor, (0..128).map(|seed| (seed, &obs))).unwrap();
    let mut seen = [false; 3];
    for (i, row) in rows.into_iter().enumerate() {
        assert_eq!(row, actor.act(&obs, &mut Rng::new(i as u64)).unwrap());
        let guard = &row.info.targets;
        assert_ne!(guard.proposal.action, 0);
        assert_eq!(guard.behavior.value, None);
        let expected = [0.25, 0.5, 0.25];
        for ((&(a, p), wanted), legal) in
            guard.behavior.policy.iter().zip(expected).zip(&obs.actions)
        {
            assert!((p - wanted).abs() < 1e-12);
            assert_eq!(a, *legal);
        }
        let mass = if row.action == 0 { 0.5 } else { 0.25 };
        assert!((row.info.probability - mass).abs() < 1e-12);
        seen[row.action] = true;
    }
    assert!(seen.into_iter().all(|yes| yes));
}

#[test]
fn an_accepted_policy_keeps_its_draw_and_action_stream() {
    let obs = View::new(0, [1, 0]);
    let mut q = QTable::default();
    q.set(0, 1, 1.).unwrap();
    let rule = Rule::EpsilonGreedy(0.25);
    let mut raw = q.policy(rule);
    let mut guarded = Guarded::new(q.policy(rule), baseline);
    let mut a = Rng::new(5);
    let mut b = a.clone();
    for _ in 0..64 {
        let expected = raw.act(&obs, &mut a).unwrap();
        let d = guarded.act(&obs, &mut b).unwrap();
        assert_eq!(expected.action, d.action);
        assert_eq!(expected, d.info.proposal);
        assert_eq!(a, b);
        assert_eq!(guarded.action_probability(&obs, &d, &3), Some(0.));
        assert_eq!(
            guarded.action_probabilities(&obs, &d, &[0, 1]),
            Some(vec![0.125, 0.875])
        );
    }
}

#[test]
fn only_collection_requests_the_proposal_cost() {
    struct Actor;
    impl ActionProbability<View, usize, ()> for Actor {
        fn action_probability(&self, _: &View, _: &Decision<usize>, a: &usize) -> Option<f64> {
            Some(f64::from(*a == 0))
        }
    }
    impl BatchPolicy<View> for Actor {
        type Action = usize;
        type Info = ();
        type Error = ();

        fn act_batch(
            &mut self,
            inputs: &mut [BatchInput<View>],
        ) -> Result<Vec<Decision<usize>>, ()> {
            for input in &mut *inputs {
                input.parts().1.next_u64();
            }
            Ok(vec![Decision::new(0); inputs.len()])
        }

        fn act_batch_with_costs(
            &mut self,
            inputs: &mut [BatchInput<View>],
        ) -> Result<crate::rl::PricedDecisions<usize, ()>, ()> {
            // Pricing fails after a successful draw.
            self.act_batch(inputs)?;
            Err(())
        }
    }
    let obs = View::new(0, [0, 1]);
    let mut inputs = BatchInput::for_reanalysis([(7, &obs)]);
    let mut guarded = Guarded::new(Actor, baseline);
    let reply = guarded.act_batch_with_costs(&mut inputs).unwrap();
    let (row, cost) = reply.into_rows().next().unwrap();
    assert_eq!(row.action, 0);
    assert_eq!(row.info.behavior.value, None);
    assert!(cost.is_zero());
    let mut expected = Rng::new(7);
    expected.next_u64();
    assert_eq!(*inputs[0].parts().1, expected);

    let mut collector = Collector::new(guarded.policy);
    assert_eq!(
        collector.act_batch_with_costs(&mut inputs),
        Err(CollectionError::Policy(()))
    );
    assert_eq!(*inputs[0].parts().1, expected);
}

#[derive(Clone, Copy)]
struct Broken(Option<f64>);

impl ActionProbability<View, usize, ()> for Broken {
    fn action_probability(&self, _: &View, _: &Decision<usize>, _: &usize) -> Option<f64> {
        self.0
    }
}

impl Policy<View> for Broken {
    type Action = usize;
    type Info = ();
    type Error = ();
    fn act(&mut self, obs: &View, rng: &mut Rng) -> Result<Decision<usize>, ()> {
        rng.next_u64();
        Ok(Decision::new(obs.state))
    }
}

impl BatchPolicy<View> for Broken {
    type Action = usize;
    type Info = ();
    type Error = ();
    fn act_batch(&mut self, inputs: &mut [BatchInput<View>]) -> Result<Vec<Decision<usize>>, ()> {
        for input in inputs {
            input.parts().1.next_u64();
        }
        match self.0 {
            Some(_) => Ok(vec![]),
            None => Err(()),
        }
    }
}

#[test]
fn bad_claims_and_wrong_batch_lengths_preserve_all_streams() {
    let obs = View::new(0, [0, 1]);
    for p in [None, Some(0.), Some(0.25), Some(f64::NAN), Some(-1.)] {
        let mut invalid = Guarded::new(Broken(p), baseline);
        let mut rng = Rng::new(7);
        for (obs, expected) in [
            (obs.clone(), Error::InvalidProbability),
            (View::new(2, [1, 0]), Error::IllegalAction),
            (View::new(0, [0, 0]), Error::DuplicateAction),
            (View::new(0, []), Error::NoActions),
        ] {
            assert_eq!(
                invalid.act(&obs, &mut rng),
                Err(CollectionError::Invalid(expected))
            );
            assert_eq!(rng, Rng::new(7));
        }
        let mut inputs = BatchInput::for_reanalysis([(7, &obs), (8, &obs)]);
        let want = if p.is_some() {
            CollectionError::Count {
                expected: 2,
                received: 0,
            }
        } else {
            CollectionError::Policy(())
        };
        assert_eq!(invalid.act_batch(&mut inputs), Err(want));
        assert_eq!(*inputs[0].parts().1, Rng::new(7));
        assert_eq!(*inputs[1].parts().1, Rng::new(8));
    }
}
