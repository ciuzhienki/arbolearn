//! Determine whether a wrong recommendation has a flat search estimate,
//! an incorrect ordering, or insufficient evidence after revaluation.
//! The winning move is only used after every recommendation is fixed.

use super::*;
use arbolearn::{
    root::{Rule, TreeRule},
    search::TreeSelector,
    utility::GeneralSum,
};
use arbolearn_device::RevaluedRoot;

const BUDGETS: [u32; 12] = [8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024];
const PILES: [usize; 5] = [8, 10, 11, 13, 14];
type Row = RevaluedRoot<GeneralSum<2>, 3>;

fn rules() -> [TreeRule; 3] {
    let greedy = TreeRule::from(Rule::GREEDY);
    [
        greedy,
        TreeRule {
            keep_prediction: true,
            ..greedy
        },
        Rule::Visits.into(),
    ]
}

fn read(table: &Table, inputs: &[Prediction]) -> Result<Vec<Row>> {
    let mut roots = Vec::new();
    let mut priors = Vec::new();
    for budget in BUDGETS {
        for n in PILES {
            let mut root = Root::new(2 * n);
            root.budget = Some(budget);
            let p = &inputs.get(root.state).ok_or("missing state")?.priors;
            let mass: f64 = p.iter().flatten().sum();
            for x in p {
                priors.push(x.ok_or("expected two actions")? / mass);
            }
            roots.push(root);
        }
    }
    let config = Config {
        budget: 1024,
        ..Config::default()
    };
    let mut forest = table.search_forest(&roots, config, 1)?;
    let values = forest.revalue_many(rules(), &priors, 1)?;
    #[cfg(feature = "cuda")]
    {
        let mut gpu = table.cuda(0).search_forest(&roots, config)?;
        let actual = gpu.revalue_many(rules(), &priors)?;
        if actual.len() != values.len() {
            return Err("incomplete device read".into());
        }
        for ((root, cpu), cuda) in roots.iter().zip(&values).zip(&actual) {
            if cpu != cuda {
                return Err(format!(
                    "device read differs for budget {:?}, {} stones, CPU {cpu:?}, CUDA {cuda:?}",
                    root.budget,
                    root.state / 2
                )
                .into());
            }
        }
    }
    Ok(values)
}

fn choices(row: &Row) -> Result<[usize; 4]> {
    let mut choices = [row.played; 4];
    for (j, choice) in choices.iter_mut().skip(1).enumerate() {
        let rule = TreeSelector::new(rules(), Rule::GREEDY, |x| {
            x.values.get(j).copied().unwrap_or(f64::NAN)
        });
        let read =
            rule.evaluate_slots(row.player, Some(row.played), row.branches.iter().copied())?;
        *choice = *read
            .targets()
            .preferred_mode(&row.played)
            .ok_or("no winner")?;
    }
    Ok(choices)
}

#[derive(Default, Debug)]
struct Summary {
    wins: usize,
    certified: usize,
    visits: u64,
    nodes: usize,
}

fn evaluate<U: arbolearn::utility::Utility>(
    table: arbolearn_device::TableGame<'_, U>,
    budget: u32,
    root: arbolearn::search::RootPolicy,
    interior: arbolearn::search::Interior,
    catch_up_limit: Option<u32>,
) -> Result<Summary> {
    use arbolearn::{
        driver,
        search::{Config, Noise, Search, Spec, StopReason},
    };
    use arbolearn_device::TableEvaluator;
    let mut result = Summary::default();
    for n in PILES {
        let mut search = Search::new(
            table.at(2 * n)?,
            Config {
                interior,
                catch_up_limit,
                ..Config::default()
            },
        );
        search.begin(Spec {
            root,
            noise: Noise::Zero,
            ..Spec::halving(budget)
        })?;
        driver::single(&mut search, &mut TableEvaluator, 1, || false)?;
        let out = search.outcome();
        let chosen = out.played_action().ok_or("missing recommendation")?;
        let correct = chosen + 1 == n % 3;
        let proven = out.stop_reason() == Some(StopReason::Solved);
        if proven && !correct {
            return Err("incorrect proof".into());
        }
        result.wins += usize::from(correct);
        result.certified += usize::from(proven);
        result.visits += out.visits().0;
        result.nodes += out.node_count();
    }
    Ok(result)
}

pub(super) fn run(table: &Table, inputs: &[Prediction]) -> Result<()> {
    let rows = read(table, inputs)?;
    println!("budget played greedy kept visits ties recovered dropped");
    let mut previous = None;
    let (chunks, remainder) = rows.as_chunks::<{ PILES.len() }>();
    if !remainder.is_empty() || chunks.len() != BUDGETS.len() {
        return Err("incomplete search batch".into());
    }
    for (budget, chunk) in BUDGETS.into_iter().zip(chunks) {
        let mut correct = [0; 4];
        let mut solved = [false; PILES.len()];
        let mut ties = 0;
        for ((row, n), hit) in chunk.iter().zip(PILES).zip(&mut solved) {
            let decision = choices(row)?;
            let best = n % 3 - 1;
            *hit = row.played == best;
            for (a, total) in decision.into_iter().zip(&mut correct) {
                *total += usize::from(a == best)
            }
            let [left, right] = row.branches.as_slice() else {
                return Err("budget did not cover both actions".into());
            };
            ties += usize::from(left.estimate == right.estimate);
            if !*hit {
                eprintln!(
                    "visits={budget} stones={n} take={} Q={:?} greedy={:?} counts={:?}",
                    row.played + 1,
                    [left.estimate.0[0], right.estimate.0[0]],
                    [left.values[0].0[0], right.values[0].0[0]],
                    [left.visits, right.visits]
                );
            }
        }
        let mut up = 0;
        let mut down = 0;
        if let Some(before) = previous.replace(solved) {
            for (old, new) in before.into_iter().zip(solved) {
                up += usize::from(!old && new);
                down += usize::from(old && !new);
            }
        }
        let [played, greedy, kept, visits] = correct;
        println!("{budget} {played} {greedy} {kept} {visits} {ties} {up} {down}");
    }
    // Keep the root rule, evaluator and budget fixed while switching
    // sharing and proofs independently. All runs start at an empty tree.
    use arbolearn::search::{Interior, RootPolicy};
    let graph = |game, budget| {
        evaluate(
            game,
            budget,
            RootPolicy::Halving { candidates: 16 },
            Interior::default(),
            None,
        )
    };
    let game = table.game::<GeneralSum<2>>(0)?;
    println!("budget separate shared bounded both certified visits nodes");
    for budget in BUDGETS {
        let separate = graph(game.with_sharing(false).with_proofs(false), budget)?;
        let shared = graph(game.with_proofs(false), budget)?;
        let bounded = graph(game.with_sharing(false), budget)?;
        let both = graph(game, budget)?;
        println!(
            "{budget} {} {} {} {} {} {} {}",
            separate.wins,
            shared.wins,
            bounded.wins,
            both.wins,
            both.certified,
            both.visits,
            both.nodes
        );
    }
    println!("budget full cap4 cap1 descend certified visits nodes");
    for budget in BUDGETS {
        let run = |limit| {
            evaluate(
                game,
                budget,
                RootPolicy::Halving { candidates: 16 },
                Interior::default(),
                limit,
            )
        };
        let plain = run(None)?;
        let four = run(Some(4))?;
        let first = run(Some(1))?;
        let descend = run(Some(0))?;
        println!(
            "{budget} {} {} {} {} {} {} {}",
            plain.wins,
            four.wins,
            first.wins,
            descend.wins,
            descend.certified,
            descend.visits,
            descend.nodes
        );
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn descending_through_shared_children_proves_each_winning_move() -> Result<()> {
    use arbolearn::search::{Interior, RootPolicy};
    let (table, _) = model::models(&[])?;
    let game = table.game::<GeneralSum<2>>(0)?;
    let search = |budget, limit| {
        evaluate(
            game,
            budget,
            RootPolicy::Halving { candidates: 16 },
            Interior::default(),
            limit,
        )
    };
    let early = search(32, Some(0))?;
    let full = search(1024, None)?;
    assert_eq!(early.certified, PILES.len());
    assert_eq!(full.certified, PILES.len());
    assert!(early.visits < full.visits);
    assert!(early.nodes <= full.nodes);
    Ok(())
}

#[test]
fn visit_backups_share_the_same_rounding_through_multiple_levels() -> Result<()> {
    let (table, inputs) = model::models(&[])?;
    let rows = read(&table, &inputs)?;
    let offset = BUDGETS
        .iter()
        .position(|&n| n == 64)
        .ok_or("no such budget")?
        * PILES.len();
    let root = rows.get(offset).ok_or("missing root")?;
    let second = root.branches.get(1).ok_or("missing action")?;
    // On the T4, contracting a product into its following sum gave
    // 0.580926779313876 instead of the scalar policy mean.
    assert_eq!(
        second.values[2],
        GeneralSum([0.5809267793138762, -0.5809267793138762])
    );
    Ok(())
}
