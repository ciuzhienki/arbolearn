use super::*;

fn fixed(id: usize, actions: impl IntoIterator<Item = usize>) -> Sequences {
    let mut seq = Sequences::default();
    seq.insert(id, actions).unwrap();
    seq
}

fn learned(id: usize) -> Skills<usize> {
    let path = Demonstration {
        steps: vec![(0, 1), (1, 0)],
        end: 2,
        gain: 1.,
    };
    let library = Skills::discover(&[path.clone(), path], [id]).unwrap();
    assert_eq!(library.entries().len(), 1);
    library
}

#[test]
fn claims_are_checked_even_without_a_shared_start() {
    let a = fixed(2, [0]);
    let b = fixed(2, [1]);
    assert!(matches!(Combined::new(a, b), Err(Invalid::Collision)));

    let reserved = Combined::new(fixed(2, [5]), fixed(4, [1])).unwrap();
    assert!(matches!(
        Combined::new(learned(5), reserved),
        Err(Invalid::Collision)
    ));
    let retired = learned(3).validated(|_| Ok::<_, Invalid>([-1.])).unwrap();
    assert!(retired.entries().is_empty());
    assert!(matches!(
        Combined::new(retired, fixed(3, [0])),
        Err(Invalid::Collision)
    ));

    // An action observed only as a primitive must stay a primitive.
    assert!(matches!(
        Combined::new(fixed(1, [0]), learned(3)),
        Err(Invalid::Collision)
    ));
}

#[test]
fn mixed_fixed_learned_and_policy_options_keep_the_same_primitive_paths() {
    let actor = PolicyOption {
        id: 4,
        policy: Actor::default(),
        initiate: |s: &Obs| s.state == 0,
        terminate: |c: &Call<'_, usize>| c.elapsed == 4,
    };
    let pair = Combined::new(actor, fixed(2, [0, 1, 0])).unwrap();
    let controller = Combined::new(learned(3), pair).unwrap();
    let mut batch = Options::new(controller, 0.5, limit(8)).unwrap();
    assert_eq!(batch.menu(at(0)).unwrap().actions, [0, 1, 3, 4, 2]);
    assert_eq!(batch.menu(at(1)).unwrap().actions, [0, 1, 2]);
    let mut single = batch.clone();
    let inputs = [0, 2, 3, 4, 2, 4, 3]
        .into_iter()
        .enumerate()
        .map(|(i, action)| {
            let remaining = match i {
                6 => 1,
                5 => 2,
                _ => 8,
            };
            Input::new(at(0), action, i as u64 + 37).with_remaining(limit(remaining))
        });
    let expected = inputs
        .clone()
        .map(|input| single.run(input, step).unwrap())
        .collect::<Vec<_>>();
    let mut rounds = Vec::new();
    let actual = batch
        .run_batch(inputs, |requests, rows| {
            rounds.push(requests.iter().map(|r| r.lane).collect::<Vec<_>>());
            for request in requests {
                rows.push(step(request.observation, request.action)?);
            }
            Ok::<_, Infallible>(())
        })
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(
        rounds,
        [
            vec![0, 1, 2, 3, 4, 5, 6],
            vec![1, 2, 3, 4, 5],
            vec![1, 3, 4],
            vec![3]
        ]
    );
    let (_, inner) = batch.controller.controllers();
    let (actor, _) = inner.controllers();
    assert_eq!(actor.policy.0, [vec![0, 0], vec![1, 1], vec![2], vec![3]]);
    assert_eq!(
        batch.work(),
        Work {
            decisions: 7,
            environment_steps: 16,
            controller_queries: 19,
            controller_batches: 5,
            dynamics_batches: 4,
        }
    );

    let (library, _) = batch.controller.into_controllers();
    let mut env = Options::new(
        Combined::new(fixed(2, [0]), library).unwrap(),
        0.5,
        limit(8),
    )
    .unwrap()
    .environment(Counter::default(), 91);
    let mut rng = Rng::new(2);
    assert_eq!(env.reset(&mut rng).unwrap().actions, [0, 1, 2, 3]);
    let after = env.step(&3, &mut rng).unwrap();
    assert_eq!(env.last(), Some(&actual[2].info));
    assert_eq!(after.reward, actual[2].next.reward);
    assert_eq!(after.observation.actions, [0, 1, 2]);
}

#[derive(Default)]
struct Log {
    id: usize,
    seen: Vec<Vec<(usize, usize, u64)>>,
    fail: bool,
    omit: bool,
    extra: Option<usize>,
}

impl Log {
    fn new(id: usize) -> Self {
        Self {
            id,
            ..Self::default()
        }
    }
}

impl OptionIds for Log {
    type Id = usize;

    fn option_ids(&self) -> impl Iterator<Item = &usize> {
        std::iter::once(&self.id)
    }
}

impl Controller<usize> for Log {
    type Error = usize;

    fn offer(&self, _: &Obs, out: &mut Vec<usize>) {
        out.push(self.id);
        out.extend(self.extra);
    }

    fn commands(
        &mut self,
        calls: &[Call<'_, usize>],
        out: &mut Vec<Command<usize>>,
    ) -> Result<(), usize> {
        assert!(!calls.is_empty());
        self.seen
            .push(calls.iter().map(|c| (c.lane, c.elapsed, c.seed)).collect());
        if !self.omit {
            out.extend(calls.iter().map(|c| Command::Act((self.id + c.lane) & 1)));
        }
        if self.fail { Err(self.id) } else { Ok(()) }
    }
}

#[test]
fn an_undeclared_offer_cannot_bypass_its_siblings_initiation_condition() {
    let mut stale = Log::new(2);
    stale.extra = Some(3);
    let pair = Combined::new(stale, fixed(3, [1])).unwrap();
    let controller = Combined::new(fixed(4, [0]), pair).unwrap();
    let mut options = Options::new(controller, 1., limit(3)).unwrap();
    let state = Discrete::new(0, [0]);
    assert_eq!(options.menu(state.clone()).unwrap().actions, [0, 4, 2]);
    assert_eq!(options.menu(at(0)).unwrap().actions, [0, 1, 4, 2, 3]);
    let result = options.run(Input::new(state, 3, 0), step);
    assert_eq!(result, Err(Error::Unavailable { lane: 0 }));
    assert_eq!(options.work(), Work::default());
}

#[test]
fn routing_preserves_seeds_slots_and_append_order_for_every_split() {
    let start = at(0);
    for mask in 0..16 {
        let mut pair = Combined::new(Log::new(4), Log::new(3)).unwrap();
        let calls = [37, 2, 15, 8]
            .into_iter()
            .enumerate()
            .map(|(i, lane)| Call {
                observation: &start,
                option: if (1 << i) & mask == 0 { &4 } else { &3 },
                elapsed: i + 2,
                lane,
                seed: lane as u64 * 19,
            })
            .collect::<Vec<_>>();
        let mut commands = vec![Command::Interrupt];
        pair.commands(&[], &mut commands).unwrap();
        pair.commands(&calls, &mut commands).unwrap();
        let mut expected = vec![Command::Interrupt];
        expected.extend(calls.iter().map(|c| Command::Act((*c.option + c.lane) & 1)));
        assert_eq!(commands, expected);
        let (left, right) = pair.controllers();
        for log in [left, right] {
            let subset = calls
                .iter()
                .filter(|c| *c.option == log.id)
                .map(|c| (c.lane, c.elapsed, c.seed))
                .collect::<Vec<_>>();
            if subset.is_empty() {
                assert!(log.seen.is_empty());
            } else {
                assert_eq!(log.seen, [subset]);
            }
        }
    }
}

#[test]
fn child_failures_and_invalid_routes_never_publish_partial_commands() {
    let start = at(0);
    let make = |id: &'static usize| Call {
        observation: &start,
        option: id,
        elapsed: 0,
        lane: *id + 21,
        seed: 1,
    };
    let mut pair = Combined::new(Log::new(2), Log::new(3)).unwrap();
    let mut out = vec![Command::Interrupt];
    assert_eq!(
        pair.commands(&[make(&2), make(&3), make(&7)], &mut out),
        Err(CombinedError::Unknown { lane: 28 })
    );
    let (left, right) = pair.controllers();
    assert!(left.seen.is_empty() && right.seen.is_empty());
    for (fail, omit, error) in [
        (2, false, CombinedError::Left(2)),
        (3, false, CombinedError::Right(3)),
        (0, true, CombinedError::Count),
    ] {
        let mut left = Log::new(2);
        let mut right = Log::new(3);
        left.fail = fail == 2;
        right.fail = fail == 3;
        right.omit = omit;
        let mut controller = Combined::new(left, right).unwrap();
        let calls = [make(&3), make(&2)];
        assert_eq!(controller.commands(&calls, &mut out), Err(error));
        assert_eq!(out, [Command::Interrupt]);
        let mut options = Options::new(controller, 1., limit(2)).unwrap();
        let result = options.run_batch(
            [0, 3, 2].map(|a| Input::new(at(0), a, 5)),
            |_, _: &mut Vec<Step<Obs>>| Err("unexpected dynamics"),
        );
        assert_eq!(result, Err(Error::Controller(error)));
        assert_eq!(options.work().environment_steps, 0);
    }
}
