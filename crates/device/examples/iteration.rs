//! Reproduce a budget regression, then use the same search to teach its next critic.
use arbolearn::rl::{
    Discrete, Policy,
    control::EpsilonGreedy,
    mdp::{Branch, Mdp},
    planning::{FiniteModel, Play},
};
use arbolearn::rng::Rng;
use arbolearn::root::{Rule as TargetRule, TrainingTargets};
use arbolearn_device::{Config, Outcome, Root, RootPolicy, Rule, Table};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Cash out for 0.6 or enter a corridor that pays zero. The first estimate inside the corridor is pessimistic. The next, right at the cutoff, is high.
    let edge = |to, reward| vec![Branch::new(1., to, reward)];
    let task = Mdp::new(
        0,
        vec![
            vec![edge(3, 0.6), edge(1, 0.)],
            vec![edge(2, 0.), vec![]],
            vec![edge(3, 0.), vec![]],
            vec![vec![], vec![]],
        ],
    )?;
    let mut graph = FiniteModel::new(&task, 1., Some(&[0., -0.1, 2., 0.]))?;
    let table = Table::from_finite(&graph)?;
    #[cfg(feature = "cuda")]
    let table = table.into_cuda(0);
    let config = Config {
        budget: 64,
        max_depth: Some(2),
        search_single_action: true,
        root: Some(RootPolicy::Interior),
        rule: Rule::Uct { c: 2. },
        ..Default::default()
    };
    let budgets = [2, 4, 8, 16, 32, 64];
    let roots = budgets.map(|budget| Root {
        budget: Some(budget),
        ..Root::new(0)
    });
    let short = table.search(&roots, config)?;
    let deep = table.search(
        &roots,
        Config {
            max_depth: Some(3),
            ..config
        },
    )?;

    // Generate synchronous targets at all live states, including the two forced moves. Their local horizons reach the true terminal payoff.
    let targets = table
        .search(&[0, 1, 2].map(Root::new), config)?
        .into_iter()
        .map(TrainingTargets::<usize>::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    graph.update_targets(targets.iter().enumerate(), EpsilonGreedy::new(0.1)?)?;
    let refreshed = table.with_finite_predictions(&graph)?;
    let learned = refreshed.search(&roots, config)?;
    let critic = table.with_values(&graph.nodes().iter().map(|n| n.value).collect::<Vec<_>>())?;
    let values_only = critic.search(&roots, config)?;

    // The initial teacher also favored the wrong action. At a visit tie,
    // UCT uses that prior. Read the first greedy Q target on the same tree to separate the effect of the play rule from the search allocation.
    let prior = graph
        .nodes()
        .first()
        .and_then(|n| n.edges.get(1))
        .ok_or("missing edge")?
        .prior;
    println!("Updated corridor prior {prior:.3}");
    println!(
        "budget   old visits   corridor Q   new visits   returns (depth 2 / 3 / critic / both / both with greedy play)"
    );
    let input = Discrete::new(0, [0, 1]);
    let score = |action| if action == Some(0) { 0.6 } else { 0. };
    for ((((budget, a), b), c), d) in budgets
        .into_iter()
        .zip(&short)
        .zip(&deep)
        .zip(&values_only)
        .zip(&learned)
    {
        let mut greedy = refreshed
            .planner(Config { budget, ..config })
            .with_rule(TargetRule::GREEDY);
        greedy.play = Play::Mode;
        let decision = greedy.act(&input, &mut Rng::new(8))?;
        if decision.info.visits != d.visits
            || decision.info.qvalues != d.qvalues
            || decision.info.action != d.action
            || decision.action != 0
        {
            return Err("greedy play must keep the tree and choose the known reward".into());
        }
        let q = a
            .qvalues
            .get(1)
            .and_then(|v| v.first())
            .ok_or("missing corridor Q")?;
        println!(
            "{budget:>6}   {:>10}   {q:>10.3}   {:>10}   {:.1} / {:.1} / {:.1} / {:.1} / {:.1}",
            format!("{:?}", a.visits),
            format!("{:?}", d.visits),
            score(a.action),
            score(b.action),
            score(c.action),
            score(d.action),
            score(Some(decision.action))
        );
    }
    let final_action = |rows: &[Outcome]| rows.last().and_then(|r| r.action);
    if short.first().and_then(|r| r.action) != Some(0)
        || learned.first().and_then(|r| r.action) != Some(1)
        || values_only.first().and_then(|r| r.action) != Some(0)
        || final_action(&short) != Some(1)
        || [&deep, &values_only, &learned]
            .into_iter()
            .any(|v| final_action(v) != Some(0))
    {
        return Err("expected a cutoff-induced loss and both corrections".into());
    }
    Ok(())
}
