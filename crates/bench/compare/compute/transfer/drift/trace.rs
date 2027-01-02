// Appended only to an instrumented copy of game.rs for an offline regression test.
type Sample = (History, u8, u8, u8);
thread_local! {
    static LOG: std::cell::RefCell<Vec<Sample>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn return_check(h: History, model: Estimate) -> u32 {
    let cfg = Config {
        seed: 19_300_000 + h.index() as u64,
        simulations: 192,
        joint_range: (-0.125, 1.),
        max_depth: 7,
        ..Config::default()
    };
    let steps = Cell::new(0);
    let mut session = Session::new_portable(1, cfg).unwrap();
    let cap = if h.len == 0 { 192 } else { 8 };
    session
        .rollouts(cap, |rng| Round {
            h,
            model,
            secret: u8::from(rng.open01() < model.coin),
            first: h.len,
            report: None,
            edge: None,
            steps: &steps,
        })
        .unwrap();
    let traces = LOG.with(|log| log.take());
    let horizon = usize::from(4 - h.len);
    assert_eq!(traces.len(), cap as usize * horizon);
    let mut n = [0; 2];
    let mut reward = [0.; 2];
    for actions in traces.chunks_exact(horizon) {
        let action = usize::from(actions[0].3);
        n[action] += 1_u32;
        assert_eq!(actions[0].0, h);
        let mut last = h.reports & 1;
        for (t, &(state, secret, g, r)) in actions.iter().enumerate() {
            assert_eq!(secret, actions[0].1);
            assert_eq!(state.len, t as u8 + h.len);
            assert_eq!(state.bit, h.bit);
            let ones = (0..state.len).filter(|i| state.cues >> i & 1 == 1).count();
            let zeros = usize::from(state.len) - ones;
            let guess = if ones == zeros {
                secret
            } else {
                u8::from(ones > zeros)
            };
            assert_eq!(g, guess);
            if r == guess {
                reward[action] += 0.75;
            }
            if r == h.bit {
                reward[action] += 0.25;
            }
            if state.len > 0 && r != last {
                reward[action] -= 0.125;
            }
            last = r;
        }
    }
    let out = session.outcome().unwrap();
    assert_eq!(out.policy.iter().map(|a| a.visits).sum::<u32>(), cap);
    for a in out.policy {
        let i = usize::from(a.action);
        assert_eq!(a.visits, n[i]);
        assert_eq!(a.probability, f64::from(n[i]) / f64::from(cap));
        let mean = reward[i] / (f64::from(n[i]) * horizon as f64);
        assert!((a.mean - mean).abs() < 1e-12);
    }
    cap
}

#[test]
fn independent_return_audit() {
    let mut count = 0;
    for (coin, cue) in [(0.5, 0.5), (0.8, 0.7), (0.11, 0.941)] {
        for len in 0..4 {
            for bit in 0..2 {
                for cues in 0..1 << len {
                    for reports in 0..1 << len {
                        count += return_check(
                            History {
                                bit,
                                len,
                                reports,
                                cues,
                            },
                            Estimate { coin, cue },
                        );
                    }
                }
            }
        }
    }
    assert_eq!(count, 5184);
}
