//! A second read of the same trees. With exact predictions, an incomplete decision must not make an unexamined winning reply disappear.

use super::*;
use arbolearn::root::{Branch, TreePolicy};

#[derive(Default)]
pub(super) struct Check {
    previous: Vec<Row>,
}

#[derive(Default)]
struct Readout {
    checked: usize,
    available: usize,
    greedy: usize,
    kept: usize,
}

impl Readout {
    fn measure(&mut self, tree: &Search<Board>, case: &Case, exact: bool) -> Result<()> {
        let player = case.root.state.to_move();
        let out = tree.outcome();
        let rows = out.revalue_many([Rule::GREEDY.into(), TreePolicy::PREDICTED.interior])?;
        let mut available = false;
        for row in &rows {
            let solved = score_for(case, row.action)?;
            available |= solved == case.best;
            self.checked += 1;
            if exact && row.values[1].of(player) != f64::from(solved) {
                return Err(format!(
                    "exact prediction changed at root action {} after revaluation",
                    row.action,
                )
                .into());
            }
        }
        self.available += usize::from(available);
        let score = |value: fn([ZeroSum; 2]) -> ZeroSum| -> Result<i32> {
            let branches = rows.iter().map(|row| Branch {
                action: row.action,
                visits: row.visits,
                value: value(row.values),
            });
            let labels = Rule::Argmax.targets(player, branches)?;
            let action = labels
                .select(Selection::Mode, &mut Rng::new(0))
                .ok_or("empty readout")?;
            score_for(case, *action)
        };
        self.greedy += usize::from(score(|[v, _]| v)? == case.best);
        self.kept += usize::from(score(|[_, v]| v)? == case.best);
        Ok(())
    }

    fn report(&self, budget: u32, control: &str) {
        println!(
            "frontier budget={budget} control={control} actions={} best_visited={} greedy={} kept={}",
            self.checked, self.available, self.greedy, self.kept
        );
    }
}

impl Check {
    pub(super) fn run(
        &mut self,
        budget: u32,
        cases: &[Case],
        learned: &Audit,
        exact: &Audit,
        flat: &Audit,
        oracle: &mut Oracle,
    ) -> Result<()> {
        let mut current = Vec::with_capacity(cases.len());
        let mut base = Readout::default();
        let mut solved = Readout::default();
        let mut both = Readout::default();
        let mut drops = 0;
        for (i, case) in cases.iter().enumerate() {
            base.measure(learned.tree(i)?, case, false)?;
            solved.measure(exact.tree(i)?, case, true)?;
            both.measure(flat.tree(i)?, case, true)?;
            let row = Row::measure(flat.tree(i)?, case, budget, oracle)?;
            if row.edges.iter().any(|e| e.q.prediction.abs() > 1e-12) {
                return Err("a solved leaf introduced prediction error".into());
            }
            if let Some(before) = self.previous.get(i)
                && before.chosen()?.q.reference > row.chosen()?.q.reference
            {
                drops += 1;
                println!("oracle_drop row={i} {}->{budget}", before.budget);
                flat.report(i, "oracle", before.choice);
                for phase in [before, &row] {
                    for action in [before.choice, row.choice] {
                        if let Some(edge) = phase.edge(action) {
                            edge.report(case.root.state.to_move(), phase.budget);
                        }
                    }
                }
            }
            current.push(row);
        }
        self.previous = current;
        base.report(budget, "learned");
        solved.report(budget, "exact_values");
        both.report(budget, "exact_flat");
        println!("oracle_drops budget={budget} count={drops}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The critic reports the solved score as an ordinary evaluation. Supplying a proof would bypass the allocation and averaging under investigation.
    struct Exact(Oracle);

    impl Evaluator<Board> for Exact {
        fn evaluate(&mut self, batch: &[&Board], out: &mut Vec<Evaluated<Move, ZeroSum>>) {
            for board in batch {
                let Some(value) = self.0.solve(board) else {
                    return;
                };
                out.push(Evaluated {
                    value,
                    ..arbolearn::driver::Uniform::predict(*board)
                });
            }
        }
    }

    #[test]
    fn solved_leaves_survive_early_elimination_and_optimistic_opponent_play() -> Result<()> {
        // Holdout rows 146 and 223 of the 1,000-position panel.
        let histories = [
            [
                26, 34, 42, 18, 19, 20, 21, 50, 11, 2, 37, 43, 25, 32, 33, 29, 13, 46, 52, 22, 10,
                51, 16, 53, 4, 17, 59, 24, 38, 44, 60, 5, 40, 45, 8, 31, 39, 9, 57, 41, 54, 47, 49,
                12, 3, 56,
            ],
            [
                19, 20, 21, 34, 45, 14, 22, 26, 18, 37, 33, 54, 43, 9, 25, 10, 17, 32, 1, 51, 40,
                0, 7, 2, 44, 13, 42, 50, 30, 16, 53, 38, 58, 31, 8, 41, 46, 6, 5, 39, 62, 59, 49,
                60, 55, 48,
            ],
        ];
        let mut cases = vec![];
        for history in histories {
            let mut board = Othello::new();
            for action in history {
                board.play(action);
            }
            let case = Case::new(board, history.to_vec()).ok_or("trivial test position")?;
            assert_eq!(case.best, 0);
            cases.push(case);
        }

        // Training replay uses the standardized transform (Pgx). The standalone network comparison uses a different Gumbel transform.
        let data = positions(Mode::Pgx, &cases);
        let mut oracle = Oracle::default();
        for (budget, choices) in [(32, [58, 24]), (128, [14, 15])] {
            let evaluator = Exact(Oracle::default());
            let plan = planner(evaluator, Mode::Pgx, budget);
            let run = Audit::record(plan, [146, 223].into_iter().zip(&data))?;
            let mut totals = Readout::default();
            for (i, (case, choice)) in cases.iter().zip(choices).enumerate() {
                let tree = run.tree(i)?;
                let row = Row::measure(tree, case, budget, &mut oracle)?;
                assert_eq!(row.choice, choice);
                assert!(row.edges.iter().all(|edge| edge.q.prediction == 0.));
                totals.measure(tree, case, true)?;
                if budget == 128 {
                    assert_eq!(row.chosen()?.q.reference, -1.);
                    if i == 0 {
                        let old = row.edge(58).ok_or("missing draw")?;
                        assert_eq!(old.visits, 9);
                        assert!(
                            row.chosen()?.q.estimate < old.q.estimate,
                            "choice {:?} draw {:?}",
                            row.chosen()?.q,
                            old.q
                        );
                        let cuts = run.cuts.first().ok_or("missing cut")?;
                        assert!(cuts.iter().any(|cut| cut.quota == 9
                            && cut.keep == 2
                            && cut.ranked.get(2).is_some_and(|&(a, _, _)| a == 58)));
                    } else {
                        let old = row.edge(24).ok_or("missing draw")?;
                        assert_eq!((row.chosen()?.visits, old.visits), (43, 43));
                        assert!(row.chosen()?.q.estimate > old.q.estimate);
                        assert!(row.chosen()?.q.decisions.get(1).is_some_and(|&v| v > 1.5));
                    }
                }
            }
            assert_eq!((totals.checked, totals.available, totals.kept), (20, 2, 2));
        }
        Ok(())
    }
}
