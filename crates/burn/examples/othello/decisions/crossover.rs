//! Swap root and interior predictions independently. Every combination
//! starts a fresh MCTS. The two frozen evaluators can reuse predictions
//! on the same position, including a revisit by a different combination.
use super::*;
use arbolearn::driver::ActorCritic;
use std::{cell::RefCell, collections::HashMap};

type Row = Evaluated<Move, ZeroSum>;
type Source<'a, M> = (&'a Prediction<M, Planes>, Views<'a>);

struct Table<'a, M> {
    models: [Source<'a, M>; 2],
    rows: HashMap<(bool, Othello), [Row; 2]>,
    error: Option<Box<dyn std::error::Error>>,
}

impl<M> Table<'_, M> {
    fn lookup(
        &mut self,
        root: bool,
        second: bool,
        batch: &[&Board],
        out: &mut Vec<Row>,
    ) -> Result<()> {
        let fresh = batch
            .iter()
            .filter_map(|b| (!self.rows.contains_key(&(root, b.0))).then_some(&b.0))
            .collect::<Vec<_>>();
        if !fresh.is_empty() {
            let [first, other] = self.models;
            let predict = |(network, views): Source<'_, M>| {
                let views = if root { views } else { views.below_root() };
                views.predict(network, &fresh)
            };
            let a = predict(first)?;
            let b = predict(other)?;
            if a.len() != fresh.len() || b.len() != fresh.len() {
                return Err("incomplete crossover predictions".into());
            }
            for ((state, a), b) in fresh.into_iter().zip(a).zip(b) {
                self.rows.insert((root, *state), [a, b]);
            }
        }
        for board in batch {
            let [a, b] = self
                .rows
                .get(&(root, board.0))
                .ok_or("missing crossover row")?;
            out.push(if second { b } else { a }.clone());
        }
        Ok(())
    }
}

// The lockstep planner asks for all roots in its first nonempty call.
// Use separate keys for that call since symmetry and calibration can
// differ between a root and an otherwise identical interior position.
struct Head<'a, 'm, M> {
    table: &'a RefCell<Table<'m, M>>,
    root: bool,
    selection: usize,
}

impl<M> Evaluator<Board> for Head<'_, '_, M> {
    fn evaluate(&mut self, batch: &[&Board], out: &mut Vec<Row>) {
        if batch.is_empty() {
            return;
        }
        let root = std::mem::take(&mut self.root);
        let second = (self.selection & if root { 1 } else { 4 }) != 0;
        let mut table = self.table.borrow_mut();
        if let Err(e) = table.lookup(root, second, batch, out) {
            out.clear();
            table.error = Some(e);
        }
    }
}

fn choices<M>(sources: [Source<'_, M>; 2], cases: &[Case], budget: u32) -> Result<Vec<Vec<Move>>> {
    // Keep all sixteen substitutions for a block together. Clearing a
    // panel-wide cache between masks made a large search predict even
    // the common prefix sixteen times. Limit unique rows per mask by
    // sizing the block before allocating any trees.
    let block = (32_768 / (budget as usize).saturating_add(1)).max(1);
    blocks(sources, cases, budget, block)
}

fn blocks<M>(
    sources: [Source<'_, M>; 2],
    cases: &[Case],
    budget: u32,
    block: usize,
) -> Result<Vec<Vec<Move>>> {
    let mut table = RefCell::new(Table {
        models: sources,
        rows: HashMap::new(),
        error: None,
    });
    let mut choices = (0..16)
        .map(|_| Vec::with_capacity(cases.len()))
        .collect::<Vec<_>>();
    for (index, chunk) in cases.chunks(block).enumerate() {
        let roots = positions(Mode::Pgx, chunk);
        table.get_mut().rows.clear();
        for (mask, actions) in choices.iter_mut().enumerate() {
            let head = |selection| Head {
                table: &table,
                root: true,
                selection,
            };
            let evaluator = ActorCritic::new(head(mask), head(mask >> 1));
            let result = distill::recommend_at(evaluator, &roots, budget, None, index * block);
            if let Some(error) = table.borrow_mut().error.take() {
                return Err(error);
            }
            actions.extend(result?.0);
        }
    }
    Ok(choices)
}

// Sum each marginal change over the 24 possible substitution orders.
// A subset of size k precedes the substituted head in k! (3-k)! orders.
// Keep integers until printing so that interactions sum exactly.
fn effects(scores: &[i64; 16]) -> [i64; 4] {
    std::array::from_fn(|slot| {
        let bit = 1usize << slot;
        scores
            .iter()
            .enumerate()
            .filter_map(|(mask, &before)| {
                if mask & bit != 0 {
                    return None;
                }
                let weight = if matches!(mask.count_ones(), 0 | 3) {
                    6
                } else {
                    2
                };
                scores
                    .get(mask | bit)
                    .map(|after| weight * (after - before))
            })
            .sum()
    })
}

fn grade(cases: &[Case], choices: &[Vec<Move>], budget: u32) -> Result<()> {
    let mut hits = [0; 16];
    let mut loss = [0; 16];
    let first = choices.first().ok_or("missing baseline")?;
    let base = regrets(cases, first)?;
    if choices.len() != hits.len() {
        return Err("missing substitution".into());
    }
    for (mask, ((correct, regret), actions)) in
        hits.iter_mut().zip(&mut loss).zip(choices).enumerate()
    {
        let scores = regrets(cases, actions)?;
        *correct = scores.iter().filter(|&&x| x == 0).count() as i64;
        *regret = scores.iter().copied().map(i64::from).sum();
        let changed = actions.iter().zip(first).filter(|(x, y)| x != y).count();
        let better = scores.iter().zip(&base).filter(|(x, y)| x < y).count();
        let worse = scores.iter().zip(&base).filter(|(x, y)| x > y).count();
        println!(
            "cross={mask} budget={budget} optimal={correct}/{} regret_sum={regret} changed={changed} better={better} worse={worse}",
            cases.len()
        );
    }
    let names = [
        "root_policy",
        "root_value",
        "interior_policy",
        "interior_value",
    ];
    for ((name, hit), cost) in names.into_iter().zip(effects(&hits)).zip(effects(&loss)) {
        println!(
            "effect={name} budget={budget} optimal={:.8} regret={:.8}",
            hit as f64 / 24.,
            cost as f64 / 24.
        );
    }
    Ok(())
}

pub(in super::super) fn cross_heads(
    [a, b]: [Agent; 2],
    cases: &[Case],
    views: Views,
    fit: Option<(&[Case], calibration::Settings)>,
    options: &[String],
) -> Result<()> {
    if !options.is_empty()
        && !matches!(options, [flag,_] if flag=="--budgets" || flag=="--row-budgets")
    {
        return Err("--cross-heads takes only a budget list".into());
    }
    let grid = Grid::parse(options, cases.len(), views)?;
    let a = frozen(&a)?;
    let b = frozen(&b)?;
    let calibrate = |network| {
        fit.map(|(rows, mode)| calibration::Heads::fit(network, rows, views, mode))
            .transpose()
    };
    let first = calibrate(&a)?;
    let second = calibrate(&b)?;
    let source = [
        (&a, first.as_ref().map_or(views, |h| views.calibrated(h))),
        (&b, second.as_ref().map_or(views, |h| views.calibrated(h))),
    ];
    for budget in grid.budgets {
        grade(cases, &choices(source, cases, budget)?, budget)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_contributions_include_interactions_once() {
        let scores = std::array::from_fn(|i| {
            30 - 5 * (i & 1) as i64 + 6 * i64::from(i & 6 == 6) + 8 * i64::from(i == 15)
        });
        assert_eq!(effects(&scores), [-72, 120, 120, 48]);
        let reverse = std::array::from_fn(|i| *scores.get(15 - i).unwrap_or(&0));
        assert_eq!(effects(&reverse), effects(&scores).map(|x| -x));
    }

    #[test]
    fn original_checkpoints_and_separate_actor_critic_match_cached_search() -> Result<()> {
        let cases = dataset(8, 2718)?;
        let device = default_device();
        let train = |seed| -> Result<_> {
            let model = ResidualNet::new(config(4, 0), &device, seed)?;
            Ok(PolicyValue::for_mover(model, Planes, &device, 0.002)?)
        };
        let first = train(203)?;
        let second = train(877)?;
        let a = frozen(&first)?;
        let b = frozen(&second)?;
        let roots = positions(Mode::Pgx, &cases);
        let (views, _) = Views::parse(&["--root-views".into(), "2".into()])?;
        let sources = [(&a, views), (&b, views)];
        let results = choices(sources, &cases, 8)?;
        assert_eq!(results, blocks(sources, &cases, 8, 3)?);
        for (mask, actor, critic) in [(0, &a, &a), (5, &b, &a), (10, &a, &b), (15, &b, &b)] {
            let model = ActorCritic::new(
                Model::new(actor).with_views(views),
                Model::new(critic).with_views(views),
            );
            let (expected, _) = distill::recommend(model, &roots, 8, None)?;
            assert_eq!(results.get(mask), Some(&expected));
        }
        grade(&cases, &results, 8)
    }
}
