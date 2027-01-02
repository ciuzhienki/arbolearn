//! A private simultaneous choice and exact best responses to empirical play.

use super::*;

struct Private {
    bit: usize,
    result: Option<GeneralSum<2>>,
}

impl Game for Private {
    type Action = usize;
    type Utility = GeneralSum<2>;
    type Key = usize;
    fn turn(&self) -> Turn<Self::Utility> {
        self.result.map_or(Turn::Simultaneous, Turn::Terminal)
    }
    fn information(&self, p: Player) -> usize {
        if p == 1 { self.bit } else { 0 }
    }
    fn action_count(&self, _: Player) -> usize {
        2
    }
    fn action(&self, _: Player, i: usize) -> usize {
        i
    }
    fn play(&mut self, actions: &[usize]) {
        // Player one wants to report its own bit. Player zero cannot see that report or the private bit before committing a guess.
        let &[guess, report] = actions else {
            panic!("joint choice")
        };
        self.result = Some(GeneralSum([
            f64::from(guess == report),
            f64::from(report == self.bit),
        ]));
    }
}

#[test]
fn simultaneous_choices_use_only_each_players_private_history() {
    for majority in [0, 1] {
        let out = rollouts(
            0,
            Config {
                simulations: 8192,
                joint_range: (0., 1.),
                ..Config::default()
            },
            |rng| Private {
                bit: majority ^ usize::from(index(rng, 5) == 0),
                result: None,
            },
        )
        .unwrap();
        assert_eq!((out.information_sets, out.edges), (3, 6));
        let guess = out.policy.iter().find(|m| m.action == majority).unwrap();
        assert!(guess.probability > 0.90, "{out:?}");
        assert!((0.74..0.86).contains(&guess.mean), "{out:?}");
    }
}

struct Payoffs {
    table: [[f64; 3]; 3],
    result: Option<ZeroSum>,
}
impl Game for Payoffs {
    type Action = usize;
    type Utility = ZeroSum;
    type Key = ();
    fn turn(&self) -> Turn<ZeroSum> {
        self.result.map_or(Turn::Simultaneous, Turn::Terminal)
    }
    fn information(&self, _: Player) {}
    fn action_count(&self, _: Player) -> usize {
        3
    }
    fn action(&self, _: Player, i: usize) -> usize {
        i
    }
    fn play(&mut self, moves: &[usize]) {
        self.result = Some(ZeroSum(self.table[moves[0]][moves[1]]));
    }
}

fn gap(table: [[f64; 3]; 3], simulations: u32, seed: u64) -> f64 {
    let policy = |p| {
        let out = rollouts(
            p,
            Config {
                simulations,
                seed,
                ..Config::default()
            },
            |_| Payoffs {
                table,
                result: None,
            },
        )
        .unwrap();
        let mut weights = [0.; 3];
        for m in out.policy {
            weights[m.action] = m.probability;
        }
        weights
    };
    // Same seed gives the two marginals from the same joint simulations.
    let (row, col) = (policy(0), policy(1));
    let best = (0..3)
        .map(|i| (0..3).map(|j| col[j] * table[i][j]).sum::<f64>())
        .fold(f64::NEG_INFINITY, f64::max);
    let worst = (0..3)
        .map(|j| (0..3).map(|i| row[i] * table[i][j]).sum::<f64>())
        .fold(f64::INFINITY, f64::min);
    best - worst
}

#[test]
fn best_response_gap_has_the_expected_scale() {
    assert!(gap([[0.5; 3]; 3], 13, 7).abs() < 1e-12);
    let cyclic = [[0., -1., 1.], [1., 0., -1.], [-1., 1., 0.]];
    assert_eq!(gap(cyclic, 1, 42), 2.);
    assert!(gap(cyclic, 8192, 42) < 0.25);
}

#[test]
#[ignore = "exact best responses in 128 seeded simultaneous games"]
fn experiment_joint_gap() {
    let mut generator = Rng::new(14821);
    let tables: Vec<_> = (0..128)
        .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| generator.open01() * 2. - 1.)))
        .collect();
    let mut previous = vec![2.; tables.len()];
    for simulations in [64, 256, 1024, 4096, 16384] {
        let gaps: Vec<_> = tables
            .iter()
            .enumerate()
            .map(|(i, &table)| gap(table, simulations, i as u64))
            .collect();
        let worse = gaps.iter().zip(&previous).filter(|(a, b)| a > b).count();
        let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
        let worst = gaps.iter().copied().fold(0., f64::max);
        println!("visits={simulations} mean={mean:.5} worst={worst:.5} worse={worse}");
        previous = gaps;
    }
}
