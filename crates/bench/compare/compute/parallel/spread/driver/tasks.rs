//! A table version of take_away/explain and finite recurrent stress inputs.

use arbolearn::rng::Rng;
use arbolearn_device::{Config, Edge, Root, State, Table};

pub struct Batch {
    pub table: Table,
    pub roots: Vec<Root>,
    pub config: Config,
    pub priors: Vec<f64>,
    pub single: bool,
    pub stones: bool,
}

fn stones(n: usize, mix: bool, rng: &mut Rng) -> (Vec<State>, Vec<Root>) {
    const BUDGETS: [u32; 12] = [8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024];
    const PILES: [usize; 5] = [8, 10, 11, 13, 14];
    assert_eq!(n, BUDGETS.len() * PILES.len());
    let states = (0..30)
        .map(|s: usize| {
            let pile = s / 2;
            let player = s % 2;
            let value = if pile == 0 {
                2.0 * player as f64 - 1.0
            } else {
                0.0
            };
            let actions = (1..=2)
                .map(|i| {
                    pile.checked_sub(i).map(|left| Edge {
                        prior: 1.0,
                        child: 2 * left + 1 - player,
                        reward: vec![0.0; 2],
                        discount: 1.0,
                    })
                })
                .collect();
            State {
                chance: false,
                player,
                value: vec![value, -value],
                actions,
            }
        })
        .collect();
    let mut roots = Vec::with_capacity(n);
    for budget in BUDGETS {
        for pile in PILES {
            let mut row = Root::new(2 * pile);
            row.budget = Some(budget);
            roots.push(row);
        }
    }
    if mix {
        for hi in (1..n).rev() {
            roots.swap(hi, rng.next_u64() as usize % (hi + 1));
        }
    }
    (states, roots)
}

fn model(n: usize, width: usize, pattern: &str, rng: &mut Rng) -> (Vec<State>, Vec<Root>) {
    const SIZE: usize = 128;
    let windy = pattern == "chance";
    let sparse = pattern == "sparse";
    let identical = pattern == "same";
    let states: Vec<State> = (0..SIZE)
        .map(|s| {
            let value = (rng.next_u64() % 65) as f64 / 64.0 - 0.5;
            let actions = (0..width)
                .map(|i| {
                    if sparse && i + 3 < width && rng.next_u64() % 8 != 0 {
                        return None;
                    }
                    let prior = (1 + rng.next_u64() % 7) as f64;
                    let reward = (rng.next_u64() % 17) as f64 / 128.0 - 0.0625;
                    Some(Edge {
                        prior,
                        child: rng.next_u64() as usize % SIZE,
                        reward: vec![reward, -reward],
                        discount: 0.9375,
                    })
                })
                .collect();
            State {
                player: s % 2,
                chance: windy && s % 4 == 1,
                value: vec![value, -value],
                actions,
            }
        })
        .collect();
    let roots = (0..n)
        .map(|i| {
            let mut s = if identical {
                8
            } else {
                rng.next_u64() as usize % SIZE
            };
            if states[s].chance {
                s += 1;
            }
            let mut root = Root::new(s);
            if sparse && i % 2 == 1 {
                root.exclude.push(width - 2);
            }
            if windy {
                root.seed = Some(rng.next_u64());
            }
            root
        })
        .collect();
    (states, roots)
}

impl Batch {
    pub fn new(
        seed: u64,
        n: usize,
        width: usize,
        budget: u32,
        precision: &str,
        pattern: &str,
    ) -> Self {
        assert!(n > 0 && width >= 2 && budget > 0);
        if pattern == "sparse" {
            assert!(width >= 3);
        }
        if pattern != "one" {
            assert!(budget >= 2);
        }
        let mut rng = Rng::new(seed);
        let game = matches!(pattern, "piles" | "shuffle");
        let (states, roots) = if game {
            assert!(budget == 1024 && width == 2);
            stones(n, pattern == "shuffle", &mut rng)
        } else {
            assert!(matches!(
                pattern,
                "same" | "chance" | "sparse" | "mixed" | "one"
            ));
            model(n, width, pattern, &mut rng)
        };
        let mut priors = Vec::with_capacity(n * width);
        for r in &roots {
            // A decision mask keeps the original scale on surviving slots.
            let edges = &states[r.state].actions;
            let mass: f64 = edges.iter().flatten().map(|e| e.prior).sum();
            for (i, edge) in edges.iter().enumerate() {
                let p = edge.as_ref().map_or(0.0, |e| e.prior / mass);
                let p = if precision == "f32" {
                    f64::from(p as f32)
                } else {
                    p
                };
                priors.push(if r.exclude.contains(&i) { 0.0 } else { p });
            }
        }
        let config = Config {
            budget,
            gumbel_scale: if pattern == "chance" { 0.5 } else { 0.0 },
            seed,
            rollout_seed: seed.rotate_left(21) as u32,
            max_depth: (pattern == "one").then_some(1),
            ..Config::default()
        };
        assert!(matches!(precision, "f32" | "f64"));
        Self {
            table: Table::new(&states).unwrap(),
            roots,
            config,
            priors,
            single: precision == "f32",
            stones: game,
        }
    }
}
