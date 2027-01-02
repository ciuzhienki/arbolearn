//! Attribute a missed decision to the two root action estimates involved.
//! The solver never supplies a value or a prior to the search.

use super::*;

#[derive(Clone, Copy)]
struct Gap {
    q: f64,
    solved: f64,
    changes: [f64; 3],
    fewer_visits: bool,
    eliminated: bool,
}

fn gap(tree: &Search<Board>, case: &Case, oracle: &mut Oracle) -> Result<Option<Gap>> {
    let root = tree.outcome();
    let choice = root.played_action().ok_or("missing recommendation")?;
    let mover = case.root.state.to_move();
    let mut best: Option<(Move, f64, u64)> = None;
    for edge in root.actions().into_iter().filter(|e| e.visits != 0) {
        if score_for(case, edge.action)? != case.best {
            continue;
        }
        let q = edge.value.ok_or("missing estimate")?.of(mover);
        if !q.is_finite() {
            return Err("nonfinite estimate".into());
        }
        let visits = u64::from(edge.visits);
        if best.is_none_or(|(_, v, n)| q > v || (q == v && visits > n)) {
            best = Some((edge.action, q, visits));
        }
    }
    let Some((optimal, _, visits)) = best else {
        return Ok(None);
    };
    let (selected, _) = root.action_visits(choice).ok_or("unvisited choice")?;
    let eliminated = root
        .halving()
        .is_some_and(|p| !p.survivors().any(|a| a == optimal));
    let a = oracle.breakdown(tree, case, choice)?;
    let b = oracle.breakdown(tree, case, optimal)?;
    let decision = |p: u8| -> Result<f64> {
        let i = p as usize;
        Ok(a.decisions.get(i).ok_or("missing mover")?
            - b.decisions.get(i).ok_or("missing mover")?)
    };
    let q = a.estimate - b.estimate;
    let solved = a.reference - b.reference;
    let changes = [
        a.prediction - b.prediction,
        decision(mover)?,
        decision(1 - mover)?,
    ];
    if solved >= 0. || (q - solved - changes.iter().sum::<f64>()).abs() > 2e-11 {
        return Err("unexplained gap".into());
    }
    Ok(Some(Gap {
        q,
        solved,
        changes,
        fewer_visits: visits < selected,
        eliminated,
    }))
}

#[derive(Default)]
struct Totals {
    count: usize,
    eliminated: usize,
    fewer_visits: usize,
    q: f64,
    solved: f64,
    terms: [f64; 3],
    reverse: [usize; 3],
}

impl Totals {
    fn add(&mut self, gap: Gap) {
        self.count += 1;
        self.eliminated += usize::from(gap.eliminated);
        self.fewer_visits += usize::from(gap.fewer_visits);
        self.q += gap.q;
        self.solved += gap.solved;
        for ((sum, count), term) in self
            .terms
            .iter_mut()
            .zip(&mut self.reverse)
            .zip(gap.changes)
        {
            *sum += term;
            // Count strict reversals of the pair at fixed visits. Several interventions can repair the same ranking. Do not add them.
            *count += usize::from(gap.q >= 0. && gap.q - term < 0.);
        }
    }

    fn report(&self, budget: u32, event: &str, optimal: &str) {
        let [prediction, own, opponent] = self.terms;
        let [p, a, b] = self.reverse;
        println!(
            "gap budget={budget} event={event} optimal={optimal} cases={} eliminated={} fewer_visits={} q={:.9} solved={:.9} prediction={prediction:.9} own={own:.9} opponent={opponent:.9} flip_prediction={p} flip_own={a} flip_opponent={b}",
            self.count, self.eliminated, self.fewer_visits, self.q, self.solved
        );
    }
}

#[derive(Default)]
struct Report {
    below: Totals,
    above: Totals,
    equal: Totals,
    unseen: usize,
}

impl Report {
    fn add(&mut self, gap: Option<Gap>) {
        match gap {
            Some(g) if g.q > 0. => self.below.add(g),
            Some(g) if g.q < 0. => self.above.add(g),
            Some(g) => self.equal.add(g),
            None => self.unseen += 1,
        }
    }
    fn report(&self, budget: u32, event: &str) {
        self.below.report(budget, event, "below");
        self.above.report(budget, event, "above");
        self.equal.report(budget, event, "equal");
        let seen = self.below.count + self.above.count + self.equal.count;
        println!(
            "coverage budget={budget} event={event} seen={seen} unseen={}",
            self.unseen
        );
    }
}

#[derive(Clone, Copy)]
enum ResultAtBudget {
    Hit,
    Miss(Option<Gap>),
}

pub(in super::super) fn attribute(
    agent: &Agent,
    cases: &[Case],
    budgets: &[u32],
    views: Views,
    errors: bool,
) -> Result<()> {
    let network = super::super::distill::frozen(agent)?;
    let positions = positions(Mode::Pgx, cases);
    let mut previous = vec![None; cases.len()];
    let mut oracle = Oracle::default();
    for &budget in budgets {
        let audit = Audit::run(
            &positions,
            planner(Model::new(&network).with_views(views), Mode::Pgx, budget),
            false,
        )?;
        let mut misses = Report::default();
        let mut drops = Report::default();
        let mut recoveries = Report::default();
        let mut optimal = 0;
        for (i, (case, last)) in cases.iter().zip(&mut previous).enumerate() {
            let tree = audit.tree(i)?;
            if score_of(case, tree)? == case.best {
                optimal += 1;
                if let Some(ResultAtBudget::Miss(old)) = *last {
                    recoveries.add(old);
                }
                *last = Some(ResultAtBudget::Hit);
            } else {
                let now = gap(tree, case, &mut oracle)?;
                misses.add(now);
                if matches!(last, Some(ResultAtBudget::Hit)) {
                    drops.add(now);
                }
                *last = Some(ResultAtBudget::Miss(now));
            }
        }
        println!(
            "attribution budget={budget} optimal={optimal}/{}",
            cases.len()
        );
        misses.report(budget, "miss");
        drops.report(budget, "drop");
        recoveries.report(budget, "recovery");
    }
    if errors {
        training::report_errors(&network, cases, views)?;
    }
    Ok(())
}

#[test]
fn reverse_only_a_misordered_pair_and_count_each_intervention_separately() {
    let mut results = Report::default();
    let error = Gap {
        q: 0.5,
        solved: -1.,
        changes: [0.5, 1.5, -0.5],
        fewer_visits: true,
        eliminated: false,
    };
    results.add(Some(error));
    results.add(Some(Gap {
        q: -0.5,
        changes: [1., -0.5, 0.],
        ..error
    }));
    results.add(Some(Gap {
        q: 0.,
        changes: [0.75, 0.5, -0.25],
        ..error
    }));
    results.add(None);
    assert_eq!(results.below.reverse, [0, 1, 0]);
    assert_eq!(results.equal.reverse, [1, 1, 0]);
    assert_eq!(results.above.reverse, [0, 0, 0]);
    assert_eq!(results.unseen, 1);
}
