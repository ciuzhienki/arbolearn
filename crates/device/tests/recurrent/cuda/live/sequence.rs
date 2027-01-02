use super::*;

#[test]
fn time_major_decisions_allow_an_aborted_call_and_report_flat_error_indices() {
    let n = 73;
    let mut shape = CudaLiveShape::new(n, 1, 1, 2);
    shape.stochastic = true;
    let cfg = Config {
        budget: 11,
        ..Config::default()
    };
    let create = || CudaLiveSearch::<f64>::new(0, shape, cfg).unwrap();
    let mut live = create();
    let mut compiled = create().with_dynamics::<CountDown>(vec![0.5]).unwrap();
    let zeros = vec![0u32; n];
    let start = CudaMatrix::from_rows(1, zeros.clone(), 0).unwrap();
    let mut invalid = zeros.clone();
    invalid[69] = CudaActions::NUMERICAL;
    let bad = CudaMatrix::from_rows(1, invalid, 0).unwrap();
    for turns in [0, usize::MAX] {
        assert!(matches!(
            compiled.submit_sequence(turns, |_, _, _| Err("unexpected callback")),
            Err(CallbackError::Search(Error::Dimensions))
        ));
    }
    let step = |turn: usize, previous: Option<CudaRows<'_, u32>>, b: &CudaLiveRoots<'_>| {
        assert_eq!(previous.is_none(), turn == 0);
        match previous {
            Some(words) => Previous::Column(words).submit(b),
            None => Previous::Start(&start).submit(b),
        }
    };
    let cancelled = live.submit_sequence(
        4,
        |turn, prev, b| {
            if turn == 2 {
                return Err("interrupted");
            }
            step(turn, prev, b)
        },
        gpu,
    );
    assert!(matches!(
        cancelled,
        Err(CallbackError::Model("interrupted"))
    ));
    let failed = compiled
        .submit_sequence(5, |turn, prev, b| {
            if turn == 3 {
                return Previous::Start(&bad).submit(b);
            }
            step(turn, prev, b)
        })
        .unwrap();
    let turns = 7;
    let batch = live.submit_sequence(turns, step, gpu).unwrap();
    let inline = compiled.submit_sequence(turns, step).unwrap();
    let single = live.submit_sequence(1, step, gpu).unwrap();
    assert_eq!(batch.words().shape(), (turns * n, 1));
    assert_eq!(batch.actions(), 2);
    drop((live, compiled, start, bad));
    let mut expected = Vec::new();
    let mut words = zeros;
    for _ in 0..turns {
        let next = reference(&words, cfg);
        words = next.action.iter().map(|x| (x + 1) as u32).collect();
        expected.extend(next.action);
    }
    assert_eq!(batch.read().unwrap(), expected);
    assert_eq!(inline.read().unwrap(), expected);
    assert_eq!(single.read().unwrap(), expected[..n]);
    assert_eq!(failed.read(), Err(Error::Transition { row: 3 * n + 69 }));
}

#[test]
fn indexed_noise_and_simulations_follow_the_decision_on_both_backends() {
    let n = 131;
    let mut shape = CudaLiveShape::new(n, 1, 1, 2);
    shape.stochastic = true;
    let cfg = Config {
        budget: 13,
        gumbel_scale: 0.875,
        seed: 0xdead_beef_cafe_4321,
        rollout_seed: 13409,
        ..Config::default()
    };
    let create = || CudaLiveSearch::<f64>::new(0, shape, cfg).unwrap();
    let mut live = create();
    let mut compiled = create().with_dynamics::<CountDown>(vec![0.5]).unwrap();
    let zeros = vec![0u32; n];
    let start = CudaMatrix::from_rows(1, zeros.clone(), 0).unwrap();
    let first = u32::MAX - 1;
    let turns = 4;
    let mut expected = Vec::new();
    let mut words = zeros;
    for i in 0..turns {
        let turn = first.wrapping_add(i as u32);
        let got = reference_at(&words, cfg, Some(turn));
        words = got.action.iter().map(|x| (x + 1) as u32).collect();
        expected.extend(got.action);
    }
    let step = |i: usize, previous: Option<CudaRows<'_, u32>>, b: &CudaLiveRoots<'_>| {
        let t = first.wrapping_add(i as u32);
        assert_eq!(b.turn, Some(t));
        assert_eq!(b.rollout_seed, rollout::turn_seed(cfg.rollout_seed, t));
        match previous {
            Some(w) => Previous::Column(w).submit(b),
            None => Previous::Start(&start).submit(b),
        }
    };
    live.sample_from(first).unwrap();
    let aborted = live.submit_actions(|_| Err("cancel"), gpu);
    assert!(matches!(aborted, Err(CallbackError::Model("cancel"))));
    let batch = live.submit_sequence(turns, step, gpu).unwrap();
    for _ in 0..2 {
        compiled.sample_from(first).unwrap();
        let inline = compiled.submit_sequence(turns, step).unwrap();
        assert_eq!(inline.read().unwrap(), expected);
    }
    assert_eq!(batch.read().unwrap(), expected);
    live.sample_from(70).unwrap();
    let plain = Previous::Start(&start);
    for t in 70..72 {
        let actual = live.run_columns(|b| plain.submit(b), gpu).unwrap();
        let expected = reference_at(&vec![0; n], cfg, Some(t));
        assert_eq!(actual.action, expected.action);
        assert_eq!(actual.visits, expected.visits);
        assert_eq!(actual.qvalues, expected.qvalues);
    }
}
