use super::*;
use std::cell::Cell;

type View = Discrete<(usize, bool), usize>;

#[test]
fn a_borrowed_skill_sees_local_keys_but_the_policy_and_dynamics_keep_the_raw_state() {
    let path = Demonstration {
        steps: vec![(0, 0), (1, 0)],
        end: 2,
        gain: 1.,
    };
    let library = Skills::discover(&[path.clone(), path], [2]).unwrap();
    let flip = |s: &View, a| a ^ usize::from(s.state.1);
    let skill = Projected::new(
        &library,
        |s: &View| {
            Discrete::new(
                s.state.0,
                s.actions.iter().map(|&a| flip(s, a)).collect::<Vec<_>>(),
            )
        },
        flip,
    );
    let options = Options::new(skill, 0.5, limit(8)).unwrap();
    for (state, enabled) in [((0, false), 0), ((0, true), 1)] {
        let menu = options.menu(Discrete::new(state, [enabled])).unwrap();
        assert_eq!(menu, Discrete::new(state, [enabled, 2]));
        let blocked = Discrete::new(state, [1 - enabled]);
        assert_eq!(options.menu(blocked.clone()).unwrap(), blocked);
    }

    let task = Counter::default()
        .map_observation(|s| Discrete::new((s.state, s.state.is_multiple_of(2)), s.actions));
    let mut env = options.environment(task, 4);
    let mut rng = Rng::new(8);
    assert_eq!(env.reset(&mut rng).unwrap().actions, [0, 1, 2]);
    assert_eq!(env.primitive_observation().unwrap().actions, [0, 1]);
    let result = env.step(&2, &mut rng).unwrap();
    // The skill emits [0, 0]. The direction flips between physical steps.
    assert_eq!(result.reward, 2. + 0.25 * 2.);
    assert_eq!(result.observation, Discrete::new((2, true), [0, 1]));
    assert_eq!(env.last().unwrap().stop, Stop::Finished);
    // A primitive chosen by the outer policy stays unchanged, even here.
    assert_eq!(env.step(&0, &mut rng).unwrap().reward, 3.);
}

#[test]
fn dropping_local_support_keeps_positions_seeds_and_stop_commands() {
    use Command::{Act, Finish, Interrupt};
    const REPLIES: [Command<usize>; 4] = [Act(0), Interrupt, Finish, Act(1)];
    let script = Script(|c| {
        let i = c.observation.state;
        assert_eq!(
            (*c.option, c.lane, c.elapsed, c.seed),
            (2, 17 - i, i + 1, 80 + i as u64)
        );
        Some(REPLIES[i])
    });
    let restored = Cell::new(0);
    let mut local = Projected::new(
        script,
        |s: &View| Discrete::new(s.state.0, if s.state.1 { vec![0, 1] } else { vec![] }),
        |s, a| {
            restored.set(restored.get() + 1);
            10 + s.state.0 * 2 + a
        },
    );
    let hidden = Discrete::new((0, false), [10, 11]);
    let mut menu = vec![8];
    local.offer(&hidden, &mut menu);
    assert_eq!(menu, [8]);
    assert_eq!(local.duration_bound(&hidden, &2), None);
    for mask in 0..16 {
        let states = [0, 1, 2, 3]
            .map(|i| Discrete::new((i, mask & (1 << i) != 0), [10 + 2 * i, 11 + 2 * i]));
        let calls = states.each_ref().map(|s| Call {
            observation: s,
            option: &2,
            lane: 17 - s.state.0,
            elapsed: s.state.0 + 1,
            seed: 80 + s.state.0 as u64,
        });
        let mut batch = vec![Act(99)];
        restored.set(0);
        local.commands(&[], &mut batch).unwrap();
        local.commands(&calls, &mut batch).unwrap();
        assert_eq!(restored.get(), (mask & 9_u32).count_ones());
        let mut scalar = vec![Act(99)];
        for (i, call) in calls.iter().enumerate() {
            local
                .commands(std::slice::from_ref(call), &mut scalar)
                .unwrap();
            let expected = match (call.observation.state.1, REPLIES[i]) {
                (false, _) => Finish,
                (true, Act(a)) => Act(10 + 2 * i + a),
                (true, stop) => stop,
            };
            assert_eq!(batch[i + 1], expected);
        }
        assert_eq!(batch, scalar);
    }
}

#[test]
fn restored_actions_cannot_hide_invalid_or_missing_local_replies() {
    let state = at(0);
    let call = Call {
        observation: &state,
        option: &2,
        lane: 9,
        elapsed: 0,
        seed: 13,
    };
    for (script, error) in [
        (
            Script(|_| Some(Command::Act(1))),
            Error::Unavailable { lane: 9 },
        ),
        (Script(|_| None), Error::Count),
    ] {
        let mut local = Projected::new(script, |_: &Obs| Discrete::new(0, [0]), |_, _| panic!());
        let mut out = vec![Command::Interrupt];
        assert_eq!(local.commands(&[call], &mut out), Err(error));
        assert_eq!(out, [Command::Interrupt]);
    }

    let mapped = Projected::new(Script(|_| Some(Command::Act(0))), Obs::clone, |_, _| 9);
    let mut invalid = Options::new(mapped, 1., limit(3)).unwrap();
    let result = invalid.run(Input::new(state, 2, 7), step);
    assert_eq!(result, Err(Error::Unavailable { lane: 0 }));
    assert_eq!(invalid.work().environment_steps, 0);
}

#[test]
fn a_nested_combination_keeps_reservations_bounds_and_separate_clocks() {
    let program = |id, actions| {
        let mut seq = Sequences::default();
        seq.insert(id, actions).unwrap();
        seq
    };
    let projected = Projected::new(
        program(2, vec![0, 1]),
        |s: &Obs| {
            Discrete::new(
                s.state,
                s.actions.iter().map(|&a| 1 - a).collect::<Vec<_>>(),
            )
        },
        |_, a| 1 - a,
    );
    for id in [0, 2] {
        assert!(matches!(
            Combined::new(projected.clone(), program(id, vec![1])),
            Err(Invalid::Collision)
        ));
    }
    let pair = Combined::new(projected, program(3, vec![0])).unwrap();
    let parent = Options::new(program(4, vec![2]), 0.5, limit(8)).unwrap();
    let child = parent.nested(pair, limit(8));
    let request = |a| Input::new(Discrete::new(0, [a]), 2, 9);
    assert_eq!(
        child.work_bound(&[request(1)]).unwrap().environment_steps,
        2
    );
    assert!(child.work_bound(&[request(0)]).is_none());
    let mut env = parent.environment(child.environment(Counter::default(), 6), 7);
    let mut rng = Rng::new(5);
    assert_eq!(env.reset(&mut rng).unwrap().actions, [0, 1, 2, 3, 4]);
    let result = env.step(&4, &mut rng).unwrap();
    assert_eq!(result.observation.state, 2);
    assert_eq!(result.reward, 2. + 0.25 * 2.);
    assert_eq!(env.last().unwrap().duration.get(), 1);
    assert_eq!(env.inner.last().unwrap().duration.get(), 2);
}
