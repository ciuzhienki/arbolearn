//! Root policy checks. A forced line after each arm supplies one new independent evaluation per pull. In the exact case the arm instead ends immediately.

mod _proofs;

use crate::alloc::candidate_limit as budget_cap;
use crate::game::{Game, ZeroSum};
use crate::search::{
    Config, Evaluation, Interior, Noise, RootPolicy, Search, Spec, Status, Transform,
};

#[derive(Clone)]
struct Bandit<'a> {
    means: &'a [f64],
    arm: Option<usize>,
    exact: bool,
}

impl Game for Bandit<'_> {
    type Action = usize;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, actions: &mut Vec<usize>) {
        if self.arm.is_none() {
            actions.extend(0..self.means.len());
        } else if !self.exact {
            actions.push(0);
        }
    }

    fn play(&mut self, a: usize) {
        self.arm.get_or_insert(a);
    }

    fn outcome(&self) -> Option<ZeroSum> {
        self.arm
            .filter(|_| self.exact)
            .map(|a| ZeroSum(self.means[a]))
    }
}

fn choose(
    game: Bandit<'_>,
    priors: &[f32],
    config: Config,
    spec: Spec<usize>,
    packet: u32,
) -> usize {
    let actions: Vec<_> = (0..game.means.len()).collect();
    let mut streams: Vec<_> = actions
        .iter()
        .map(|&i| {
            crate::rng::Rng::new(config.seed ^ (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        })
        .collect();
    let exact = game.exact;
    let means = game.means;
    let mut search = Search::new(game, config);
    let budget = spec.budget.unwrap();
    search.begin(spec).unwrap();
    let mut requests = Vec::new();
    loop {
        let report = search.step(packet, &mut requests);
        if matches!(report.status, Status::Finished(_)) {
            break;
        }
        assert!(report.placed > 0 || !requests.is_empty());
        for r in requests.drain(..) {
            let evaluation = match r.state.arm {
                None => Evaluation {
                    value: ZeroSum(0.5),
                    actions: &actions,
                    priors,
                },
                Some(a) => {
                    let u = (streams[a].next_u64() >> 11) as f64 / (1_u64 << 53) as f64;
                    Evaluation {
                        value: ZeroSum(f64::from(u < r.state.means[a])),
                        actions: &[0],
                        priors: &[1.0],
                    }
                }
            };
            search.resolve(r.token, evaluation).unwrap();
        }
    }
    let outcome = search.outcome();
    assert_eq!(
        outcome.actions().iter().map(|a| a.new_visits).sum::<u32>(),
        budget
    );
    // Only a fully evaluated support has known Q on every positive-prior arm.
    // The policy target is different from the action sampled with Gumbel noise.
    if exact {
        let policy = search.improved_root();
        assert_eq!(policy.len(), priors.len());
        assert!(policy.iter().all(|&p| p.is_finite() && p >= 0.));
        assert!((policy.iter().sum::<f64>() - 1.).abs() < 1e-10);
        let mut complete = true;
        let mut expectation = 0.;
        let mut prior_value = 0.;
        for (edge, &p) in policy.iter().enumerate() {
            let a = search.store.action(search.root, edge as u32).unwrap();
            if priors[a] == 0. {
                assert_eq!(p, 0.);
            } else {
                complete &= search
                    .store
                    .stat(search.root, edge as u32)
                    .is_some_and(|i| search.store.stats.visits[i] > 0);
            }
            prior_value += means[a] * f64::from(priors[a]);
            expectation += means[a] * p;
        }
        if complete {
            let mass: f64 = priors.iter().copied().map(f64::from).sum();
            assert!(expectation + 1e-7 >= prior_value / mass);
        }
    }
    outcome.played_action().unwrap()
}

#[test]
fn exact_halving_never_loses_to_the_same_prior_draw() {
    let means = [0.1, 0.9, 0.2, 0.5, 0.0, 0.7, 1.0];
    let priors = [9., 5., 4., 3., 2., 1., 0.];
    let game = Bandit {
        means: &means,
        arm: None,
        exact: true,
    };
    let mut improvements = 0;
    for seed in 0..64 {
        for transform in [Transform::Standardized, Transform::Gumbel] {
            let play = |budget, candidates, packet| {
                choose(
                    game.clone(),
                    &priors,
                    Config {
                        seed,
                        transform,
                        ..Config::default()
                    },
                    Spec {
                        root: RootPolicy::Halving { candidates },
                        noise: Noise::Drawn,
                        ..Spec::halving(budget)
                    },
                    packet,
                )
            };
            // A single candidate is exactly the Gumbel-max sample from the prior.
            let prior = play(1, 1, 1);
            assert!(priors[prior] > 0.);
            for (budget, candidates) in [(2, 2), (3, 6), (5, 5), (9, 3), (32, 16)] {
                for packet in [1, 4] {
                    let a = play(budget, candidates, packet);
                    assert!(priors[a] > 0.);
                    assert!(
                        means[a] >= means[prior],
                        "{seed} {transform:?} {budget} {packet}"
                    );
                    improvements += usize::from(means[a] > means[prior]);
                }
            }
        }
    }
    assert!(improvements > 0);
}

#[test]
fn wide_exact_search_is_limited_by_candidate_coverage() {
    let priors = [1.; 64];
    for budget in [16, 64, 256] {
        for candidates in [16, budget_cap(budget), budget.min(64)] {
            let mut hits = 0;
            for best in 0..64 {
                let mut means = [0.5; 64];
                means[best] = 0.75;
                let a = choose(
                    Bandit {
                        means: &means,
                        arm: None,
                        exact: true,
                    },
                    &priors,
                    Config::default(),
                    Spec {
                        root: RootPolicy::Halving { candidates },
                        noise: Noise::Zero,
                        ..Spec::halving(budget)
                    },
                    1,
                );
                hits += u32::from(a == best);
            }
            assert_eq!(hits, candidates);
        }
    }
}

#[test]
fn noisy_bandit_smoke() {
    assert_eq!(budget_cap(16), 5);
    assert_eq!(budget_cap(256), 42);
    compare(8, 16, 4);
}

/// Each seed randomizes the location of the good arm. A shared stream per (seed, arm) gives identical rewards on matching pull numbers across rules.
fn compare(width: usize, budget: u32, trials: usize) {
    let priors = vec![1.0; width];
    let mut hits = [0; 5];
    let mut wins = [0; 5];
    let mut losses = [0; 5];
    for seed in 0..trials as u64 {
        let mut means = vec![0.5; width];
        let best = (crate::rng::Rng::new(seed ^ 0x0bad_5eed).next_u64() % width as u64) as usize;
        means[best] = 0.75;
        let game = Bandit {
            means: &means,
            arm: None,
            exact: false,
        };
        let mut baseline = false;
        for (i, (root, interior)) in [
            (Spec::<usize>::halving(budget).root, Interior::Tracking),
            (
                RootPolicy::Halving {
                    candidates: budget_cap(budget),
                },
                Interior::Tracking,
            ),
            (
                RootPolicy::Interior,
                Interior::Puct {
                    c: 1.25,
                    fpu: 0.2,
                    loss: None,
                },
            ),
            (RootPolicy::Interior, Interior::Uct { c: 2.0 }),
            (
                RootPolicy::Halving { candidates: budget },
                Interior::Tracking,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let a = choose(
                game.clone(),
                &priors,
                Config {
                    seed,
                    interior,
                    ..Config::default()
                },
                Spec {
                    root,
                    noise: Noise::Zero,
                    ..Spec::halving(budget)
                },
                1,
            );
            if i == 0 {
                baseline = a == best;
            }
            hits[i] += usize::from(a == best);
            wins[i] += usize::from(a == best && !baseline);
            losses[i] += usize::from(a != best && baseline);
        }
    }
    for (i, name) in ["default", "budget", "puct", "uct", "uncapped"]
        .iter()
        .enumerate()
    {
        let regret = 0.25 * (1.0 - hits[i] as f64 / trials as f64);
        println!(
            "{width} {budget} {name} {trials} {} {regret:.6} {} {}",
            hits[i], wins[i], losses[i]
        );
    }
}

#[test]
#[ignore = "candidate coverage and prior reliability under paired noise"]
fn experiment_prior_reliability() {
    // Eight preferred actions, each with eight times the prior mass of a tail action. Randomize the best slot within its stratum on every trial.
    for noise in [Noise::Zero, Noise::Drawn] {
        for budget in [16, 128, 256] {
            for group in ["flat", "head", "tail"] {
                let mut priors = [1.0; 64];
                if group != "flat" {
                    priors[..8].fill(8.);
                }
                let mut hits = [0; 3];
                let (mut gains, mut losses) = (0, 0);
                for seed in 1024..2048 {
                    let mut means = [0.5; 64];
                    let draw = crate::rng::Rng::new(seed ^ 0x67aa).next_u64() as usize;
                    let best = match group {
                        "flat" => draw % 64,
                        "head" => draw % 8,
                        _ => 8 + draw % 56,
                    };
                    means[best] = 0.75;
                    let game = Bandit {
                        means: &means,
                        arm: None,
                        exact: false,
                    };
                    let mut hit = [false; 3];
                    for (j, cap) in [16, budget_cap(budget), budget].into_iter().enumerate() {
                        hit[j] = choose(
                            game.clone(),
                            &priors,
                            Config {
                                seed,
                                ..Config::default()
                            },
                            Spec {
                                root: RootPolicy::Halving { candidates: cap },
                                noise,
                                ..Spec::halving(budget)
                            },
                            1,
                        ) == best;
                        hits[j] += usize::from(hit[j]);
                    }
                    gains += usize::from(hit[1] && !hit[0]);
                    losses += usize::from(!hit[1] && hit[0]);
                }
                println!("{noise:?} {budget} {group} fixed/auto/all {hits:?} +{gains} -{losses}");
            }
        }
    }
}

#[test]
#[ignore = "paired Bernoulli simple regret experiment"]
fn experiment_bandit_regret() {
    println!("arms visits rule seeds optimal mean_regret wins_vs_default losses_vs_default");
    for width in [8, 64] {
        for budget in [16, 64, 256] {
            compare(width, budget, 1024);
        }
    }
}

#[test]
fn sparse_regularized_packets_follow_the_reported_dense_target() {
    let mut rng = crate::rng::Rng::new(761);
    let mut packets = 0;
    for width in [3, 17, 131] {
        let actions: Vec<_> = (0..width).collect();
        for seed in 0..12 {
            let priors: Vec<_> = actions
                .iter()
                .map(|&i| {
                    if i > 1 && i % 7 == 0 {
                        0.
                    } else {
                        rng.open01() as f32
                    }
                })
                .collect();
            let means: Vec<_> = actions.iter().map(|_| rng.open01()).collect();
            let mut s = Search::new(
                Bandit {
                    means: &means,
                    arm: None,
                    exact: true,
                },
                Config {
                    interior: Interior::Regularized,
                    ..Config::default()
                },
            );
            s.begin(Spec {
                root: RootPolicy::Interior,
                noise: Noise::Zero,
                exclude: if seed % 2 == 0 { vec![2] } else { vec![] },
                ..Spec::halving(1024)
            })
            .unwrap();
            let mut requests = Vec::new();
            s.step(1, &mut requests);
            s.resolve(
                requests.pop().unwrap().token,
                Evaluation {
                    value: ZeroSum(0.),
                    actions: &actions,
                    priors: &priors,
                },
            )
            .unwrap();
            for k in [1, 2, 7, 3, 32, 13, 64] {
                let stats = s.outcome().actions();
                let mut want: Vec<_> = stats.iter().map(|a| a.visits).collect();
                let end = f64::from(want.iter().sum::<u32>() + k);
                assert!((stats.iter().map(|a| a.improved).sum::<f64>() - 1.).abs() < 1e-12);
                for _ in 0..k {
                    let deficit = |i: usize| stats[i].improved * end - f64::from(want[i]);
                    let i = (0..width)
                        .rev()
                        .max_by(|&a, &b| deficit(a).total_cmp(&deficit(b)))
                        .unwrap();
                    assert!(stats[i].improved > 0.);
                    want[i] += 1;
                }
                assert_eq!(s.step(k, &mut requests).placed, k);
                assert!(requests.is_empty());
                assert_eq!(
                    s.outcome()
                        .actions()
                        .iter()
                        .map(|a| a.visits)
                        .collect::<Vec<_>>(),
                    want
                );
                packets += 1;
            }
        }
    }
    println!("reverse KL packets={packets}");
}
