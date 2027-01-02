use super::*;

struct Aim {
    target: f64,
    turn: Turn<ZeroSum>,
    depth: u8,
}
impl Game for Aim {
    type Action = f64;
    type Key = u8;
    type Utility = ZeroSum;

    fn turn(&self) -> Turn<ZeroSum> {
        self.turn
    }
    fn information(&self, _: Player) -> u8 {
        self.depth
    }
    fn generated(&self, p: Player) -> bool {
        p == 0
    }
    fn action_count(&self, p: Player) -> usize {
        assert_eq!(p, 1);
        2
    }
    fn action(&self, p: Player, seed: usize) -> f64 {
        if p == 0 {
            Rng::new(seed as u64).open01()
        } else {
            seed as f64
        }
    }
    fn play(&mut self, moves: &[f64]) {
        if self.depth > 0 {
            self.depth -= 1;
            return;
        }
        let x = moves[0];
        assert!((0.0..=1.0).contains(&x));
        self.turn = Turn::Terminal(ZeroSum(1.0 - (self.target - x).abs()));
    }
}

fn aim(seed: u64, simulations: u32, target: f64, turn: Turn<ZeroSum>, depth: u8) -> Outcome<f64> {
    rollouts(
        0,
        Config {
            seed,
            simulations,
            ..Config::default()
        },
        |_| Aim {
            target,
            turn,
            depth,
        },
    )
    .unwrap()
}

#[test]
fn an_omitted_chance_sampler_fails_after_a_generated_move() {
    struct Proposal(Turn<ZeroSum>);
    impl Game for Proposal {
        type Action = usize;
        type Key = ();
        type Utility = ZeroSum;

        fn turn(&self) -> Turn<ZeroSum> {
            self.0
        }
        fn information(&self, _: Player) {}
        fn generated(&self, _: Player) -> bool {
            true
        }
        fn action(&self, _: Player, seed: usize) -> usize {
            seed
        }
        fn play(&mut self, _: &[usize]) {
            self.0 = Turn::Chance;
        }
    }

    let sample = |_: &mut Rng| Proposal(Turn::Decision(0));
    assert_eq!(
        rollouts(0, Config::default(), sample),
        Err(Error::MissingChance)
    );
}

#[test]
fn proposals_widen_without_enumeration_and_replay_exactly() {
    for n in [1, 2, 4, 5, 64, 65, 4096] {
        let run = || aim(42, n, 0.6, Turn::Decision(0), 0);
        let out = run();
        assert_eq!(run(), out);
        assert_eq!(out.edges, (n - 1).isqrt() as usize + 1);
        assert_eq!(out.policy.iter().map(|m| m.visits).sum::<u32>(), n);
        for arm in out.policy {
            assert_eq!(arm.mean, 1.0 - (arm.action - 0.6).abs());
        }
    }
    for turn in [Turn::Decision(0), Turn::Simultaneous] {
        for depth in [0, 2] {
            let out = aim(18, 100, 0.3, turn, depth);
            assert_eq!(
                out.information_sets,
                (1 + depth as usize) * if turn == Turn::Simultaneous { 2 } else { 1 }
            );
            assert_eq!(out.policy.iter().map(|m| m.visits).sum::<u32>(), 100);
        }
    }
}

#[test]
fn continuous_recommendation_tracks_the_known_optimum() {
    for n in [64, 1024, 4096] {
        let mut regret = 0.;
        for seed in 0..128 {
            let target = Rng::new(seed ^ 0xdecaf).open01();
            let out = aim(seed, n, target, Turn::Decision(0), 0);
            regret += (out.best().unwrap() - target).abs();
        }
        println!("continuous n={n} mean loss={:.6}", regret / 128.);
        assert!(regret / 128. < 1.5 / (n as f64).sqrt());
    }
}

#[test]
fn a_generated_policy_survives_chunk_boundaries_and_extension() {
    for turn in [Turn::Decision(0), Turn::Simultaneous] {
        let mut s = Session::new(
            0,
            Config {
                simulations: 16,
                seed: 77,
                ..Config::default()
            },
        )
        .unwrap();
        for total in [1, 8, 16, 17, 27, 64, 257] {
            s.extend_to(total);
            s.rollouts(total - s.completed(), |_| Aim {
                target: 0.613,
                turn,
                depth: 1,
            })
            .unwrap();
            assert_eq!(s.outcome(), Some(aim(77, total, 0.613, turn, 1)));
        }
    }
}

#[test]
fn reweighting_the_same_draws_preserves_their_order_and_empirical_mean() {
    use crate::root::Rule;
    let out = aim(93, 512, 0.45, Turn::Decision(0), 0);
    let old = out.training_targets();
    assert_eq!(out.targets_with(Rule::Visits).unwrap(), old);
    let greedy = out.targets_with(Rule::GREEDY).unwrap();
    let expected = out.policy.iter().map(|a| a.mean).reduce(f64::max).unwrap();
    assert_eq!(greedy.value, Some(expected));
    assert!(greedy.value > old.value);
    assert_eq!(old.policy.len(), 23);
    for ((a, _), b) in greedy.policy.iter().zip(&out.policy) {
        assert_eq!(*a, b.action);
    }
}
