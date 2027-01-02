//! Distill a planner into a student that can act without search. Both players share the student.
//! Only the final check knows the winning rule. Self-play supplies all labels.

mod common;

use arbolearn::driver::{Evaluated, Evaluator};
use arbolearn::game::{Game, ZeroSum};
use arbolearn::rl::Runner;
use arbolearn::rl::planning::{GameEnv, Planner, Play, SearchRow};
use arbolearn::rl::returns::lambda_returns;
use common::Pile;
use std::collections::HashMap;

#[derive(Default)]
struct Estimate {
    mass: HashMap<u8, f64>,
    total: f64,
    count: u32,
}

#[derive(Default)]
struct Student(HashMap<(u8, u8), Estimate>);

impl Student {
    fn learn(&mut self, game: &[SearchRow<Pile>]) -> Result<(), arbolearn::rl::returns::Error> {
        // Complete games need no estimate after the final step. Rewards always use player zero's coordinates.
        let returns = lambda_returns(game, 1.0, 1.0, |_| ZeroSum(0.0))?;
        for (step, payoff) in game.iter().zip(returns) {
            let pile = &step.observation.state;
            let estimate = self.0.entry((pile.stones, pile.player)).or_default();
            for &(action, prob) in &step.info.policy {
                *estimate.mass.entry(action).or_default() += prob;
            }
            estimate.total += payoff.0;
            estimate.count += 1;
        }
        Ok(())
    }

    fn predict(&self, pile: &Pile) -> Evaluated<u8, ZeroSum> {
        let mut actions = Vec::new();
        pile.legal_actions(&mut actions);
        let estimate = self.0.get(&(pile.stones, pile.player));
        let value = ZeroSum(estimate.map_or(0.0, |e| e.total / f64::from(e.count)));
        let priors = actions
            .iter()
            .map(|a| {
                estimate.map_or(1.0, |e| {
                    (e.mass.get(a).copied().unwrap_or(0.0) / f64::from(e.count)) as f32
                })
            })
            .collect();
        Evaluated {
            actions,
            priors,
            value,
        }
    }
}

impl Evaluator<Pile> for Student {
    fn evaluate(&mut self, batch: &[&Pile], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        out.extend(batch.iter().map(|pile| self.predict(pile)));
    }
}

fn train(seed: u64) -> Result<Student, Box<dyn std::error::Error>> {
    let env = GameEnv::new(|rng| Pile {
        stones: 1 + rng.index(12).unwrap_or_default() as u8,
        player: u8::from(rng.open01() < 0.5),
    });
    let mut runner = Runner::new(env, seed);
    let mut planner = Planner::new(Student::default(), 64);
    planner.play = Play::Improved;
    let mut game = Vec::new();
    for _ in 0..240 {
        loop {
            let row = runner.step(&mut planner)?;
            let finished = row.next.end.done();
            game.push(row);
            if finished {
                break;
            }
        }
        planner.evaluator.learn(&game)?;
        game.clear();
    }
    Ok(planner.evaluator)
}

// Use a deterministic tie break. Compare both sides in every winning state of the training domain.
fn correct(student: &Student) -> usize {
    let mut hits = 0;
    for player in 0..=1 {
        for stones in (1..=12).filter(|n| n % 3 != 0) {
            let pred = student.predict(&Pile { player, stones });
            let action = pred
                .actions
                .into_iter()
                .zip(pred.priors)
                .max_by(|a, b| a.1.total_cmp(&b.1));
            if action.is_some_and(|(a, _)| (stones - a) % 3 == 0) {
                hits += 1;
            }
        }
    }
    hits
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let before = correct(&Student::default());
    let after = correct(&train(11)?);
    println!(
        "Without search, {before}/16 winning moves before training and {after}/16 after 240 self-play games."
    );
    Ok(())
}

#[test]
fn the_student_can_play_without_search_for_either_side() -> Result<(), Box<dyn std::error::Error>> {
    assert!(correct(&Student::default()) < 16);
    for seed in [11, 58, 93] {
        let student = train(seed)?;
        assert_eq!(correct(&student), 16);
        for player in 0..=1 {
            let prediction = student.predict(&Pile { stones: 2, player });
            assert!(prediction.value.0 * if player == 0 { 1.0 } else { -1.0 } > 0.0);
        }
    }
    Ok(())
}
