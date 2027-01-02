//! Score the raw policy and value at the root, and the value head on every child, independently of the tree policy.
//! Use fixed player coordinates for the decision, mover coordinates for errors.

use super::*;
use arbolearn::{game::Game, root::Rule};

#[derive(Clone, Copy, Default)]
struct Group {
    count: usize,
    sum: f64,
    squared: f64,
}

impl Group {
    fn observe(&mut self, value: f64, target: f64) {
        self.count += 1;
        self.sum += value;
        self.squared += (value - target).powi(2);
    }

    fn print(&self, kind: &str, label: &str) {
        if self.count != 0 {
            let n = self.count as f64;
            println!(
                "{kind}_label={label} count={} mean={:.8} mse={:.8}",
                self.count,
                self.sum / n,
                self.squared / n
            );
        }
    }
}

#[derive(Default)]
struct Report {
    groups: [Group; 3],
    total: Group,
    decisions: usize,
    exact: usize,
    regret: f64,
    terminals: usize,
}

fn measure(cases: &[Case], predictions: &[ZeroSum]) -> Result<Report> {
    let mut report = Report::default();
    let mut rest = predictions;
    let (mut scores, mut labels, mut policy) = (Vec::new(), Vec::new(), Vec::new());
    for case in cases {
        let (values, next) = rest
            .split_at_checked(case.outcomes.len())
            .ok_or("missing child predictions")?;
        rest = next;
        scores.clear();
        labels.clear();
        for (i, value) in values.iter().enumerate() {
            let (state, target) = case.child(i)?;
            if state.outcome().is_none() {
                let y = target.of(state.to_move());
                let guess = value.of(state.to_move());
                let group = [-1., 0., 1.]
                    .iter()
                    .position(|&v| v == y)
                    .and_then(|k| report.groups.get_mut(k))
                    .ok_or("bad child label")?;
                group.observe(guess, y);
                report.total.observe(guess, y);
            } else {
                report.terminals += 1;
            }
            scores.push(value.of(case.root.state.to_move()));
            labels.push(target.of(case.root.state.to_move()));
        }
        if !case.informative() {
            continue;
        }
        report.decisions += 1;
        policy.resize(scores.len(), 0.);
        // A depth-one tree visits all branches exactly once. Only the predictions select a move, then the solver grades that move.
        let achieved =
            Rule::Argmax.write_targets_with(&scores, &labels, None, None, &mut policy)?;
        let gap = f64::from(case.best) - achieved;
        report.exact += usize::from(gap == 0.);
        report.regret += gap;
    }
    if !rest.is_empty() || cases.is_empty() {
        return Err("inconsistent child predictions".into());
    }
    Ok(report)
}

#[derive(Default)]
struct RootLoss {
    count: usize,
    optimal: usize,
    regret: u64,
    entropy: f64,
    cross_entropy: f64,
    kl: f64,
    value: Group,
    groups: [Group; 3],
}

impl RootLoss {
    fn observe(
        &mut self,
        case: &Case,
        actions: &[Move],
        priors: &[f32],
        value: ZeroSum,
    ) -> Result<()> {
        if actions != case.root.actions || priors.len() != actions.len() {
            return Err("inconsistent root actions".into());
        }
        let target = f64::from(case.best);
        let estimate = value.of(case.root.state.to_move());
        let group = match case.best {
            -1 => 0,
            0 => 1,
            1 => 2,
            _ => return Err("bad root label".into()),
        };
        self.groups
            .get_mut(group)
            .ok_or("bad root group")?
            .observe(estimate, target);
        self.value.observe(estimate, target);
        if !case.informative() {
            return Ok(());
        }
        // Every optimal move is a valid teacher, including ties. Score the rounded priors consumed by search without flooring zeros.
        let target = case
            .outcomes
            .iter()
            .map(|&(_, v)| f64::from(v == case.best))
            .collect::<Vec<_>>();
        let scores = priors.iter().copied().map(f64::from).collect::<Vec<_>>();
        let loss = arbolearn::root::policy_loss(&target, &scores)?;
        let (choice, _) = arbolearn::root::masked_argmax(&scores, None, None)?;
        let (_, outcome) = case.outcomes.get(choice).ok_or("missing solved move")?;
        self.regret += u64::try_from(case.best - outcome)?;
        self.optimal += usize::from(*outcome == case.best);
        self.count += 1;
        self.entropy += loss.entropy;
        self.cross_entropy += loss.cross_entropy;
        self.kl += loss.kl;
        Ok(())
    }

    fn evaluate<M>(model: &Prediction<M, Planes>, cases: &[Case], views: Views) -> Result<Self> {
        let mut result = Self::default();
        for chunk in cases.chunks(128) {
            let states = chunk.iter().map(|c| &c.root.state).collect::<Vec<_>>();
            let rows = views.predict(model, &states)?;
            if rows.len() != chunk.len() {
                return Err("missing root predictions".into());
            }
            for (case, row) in chunk.iter().zip(rows) {
                result.observe(case, &row.actions, &row.priors, row.value)?;
            }
        }
        Ok(result)
    }

    fn print(&self) {
        let value_mse = self.value.squared / self.value.count as f64;
        if self.count == 0 {
            println!(
                "roots={} value_mse={value_mse:.8} decisions=0",
                self.value.count
            );
        } else {
            let n = self.count as f64;
            println!(
                "roots={} entropy={:.8} policy_ce={:.8} policy_kl={:.8} value_mse={value_mse:.8} decisions={}",
                self.value.count,
                self.entropy / n,
                self.cross_entropy / n,
                self.kl / n,
                self.count
            );
        }
        for (group, label) in self.groups.iter().zip(["loss", "draw", "win"]) {
            group.print("root", label);
        }
    }
}

// Grade exported weights on the original solved decisions, independent of the teacher smoothing, auxiliary value task, and averaging schedule.
// Only informative cases enter this comparison. Otherwise the policy and value denominators would describe two different panels.
pub(super) fn compare_roots<M>(
    model: &Prediction<M, Planes>,
    views: Views,
    training: &[Case],
    test: &[Case],
) -> Result<()> {
    for (split, cases) in [("train", training), ("test", test)] {
        let loss = RootLoss::evaluate(model, cases, views)?;
        if loss.count == 0 || loss.count != cases.len() {
            return Err("root loss comparison requires solved decisions".into());
        }
        let n = loss.count as f64;
        println!(
            "split={split} roots={} policy_ce={:.10} policy_kl={:.10} value_mse={:.10} optimal={} regret_sum={}",
            loss.count,
            loss.cross_entropy / n,
            loss.kl / n,
            loss.value.squared / n,
            loss.optimal,
            loss.regret
        );
    }
    Ok(())
}

pub(in super::super) fn report<M>(
    model: &Prediction<M, Planes>,
    cases: &[Case],
    views: Views,
) -> Result<()> {
    let r = children(model, cases, views)?;
    RootLoss::evaluate(model, cases, views)?.print();
    print_children(&r);
    Ok(())
}

fn children<M>(model: &Prediction<M, Planes>, cases: &[Case], views: Views) -> Result<Report> {
    let children = diagnosis::children(cases)?;
    let mut values = Vec::with_capacity(children.len());
    for chunk in children.chunks(128) {
        let states = chunk
            .iter()
            .filter_map(|(s, _)| s.outcome().is_none().then_some(s))
            .collect::<Vec<_>>();
        let mut rows = if states.is_empty() {
            Vec::new()
        } else {
            views.below_root().predict(model, &states)?
        }
        .into_iter();
        for (s, _) in chunk {
            values.push(match s.outcome() {
                Some(value) => value,
                None => rows.next().ok_or("missing prediction")?.value,
            });
        }
        if rows.next().is_some() {
            return Err("too many predictions".into());
        }
    }
    measure(cases, &values)
}

fn print_children(r: &Report) {
    for (group, label) in r.groups.iter().zip(["loss", "draw", "win"]) {
        group.print("child", label);
    }
    r.total.print("child", "all");
    if r.decisions > 0 {
        println!(
            "depth=1 optimal={}/{} regret_sum={} terminals={}",
            r.exact, r.decisions, r.regret, r.terminals
        );
    } else {
        println!("depth=1 decisions=0 terminals={}", r.terminals);
    }
}

// All components are losses. Normalize within one fit before pairing fits, so a larger test panel cannot outweigh a different training seed.
pub(super) type Losses = std::collections::BTreeMap<String, f64>;

pub(super) fn quality<M>(
    model: &Prediction<M, Planes>,
    train: &[Case],
    test: &[Case],
) -> Result<Losses> {
    let mut losses = Losses::new();
    let views = Views::default();
    for (split, cases) in [("train", train), ("test", test)] {
        let r = RootLoss::evaluate(model, cases, views)?;
        if r.count == 0 || r.count != cases.len() {
            return Err("quality comparison requires solved decisions".into());
        }
        let n = r.count as f64;
        for (name, total) in [
            ("policy_ce", r.cross_entropy),
            ("policy_kl", r.kl),
            ("value_mse", r.value.squared),
            ("mistakes", (r.count - r.optimal) as f64),
            ("regret", r.regret as f64),
        ] {
            losses.insert(format!("{split}.{name}"), total / n);
        }
    }
    let r = children(model, test, views)?;
    if r.total.count == 0 || r.decisions != test.len() {
        return Err("need nonterminal children for a quality comparison".into());
    }
    let n = r.decisions as f64;
    losses.insert(
        "child.value_mse".into(),
        r.total.squared / r.total.count as f64,
    );
    losses.insert("depth1.mistakes".into(), (r.decisions - r.exact) as f64 / n);
    losses.insert("depth1.regret".into(), r.regret / n);
    Ok(losses)
}

#[test]
fn grade_in_the_parent_frame_and_measure_in_the_child_frame() -> Result<()> {
    let cases = dataset(16, 8134)?;
    let next = diagnosis::children(&cases)?;
    let mut oracle = next.iter().map(|(_, v)| *v).collect::<Vec<_>>();
    let perfect = measure(&cases, &oracle)?;
    assert_eq!(perfect.total.squared, 0.);
    assert_eq!(perfect.exact, cases.len());
    assert_eq!(perfect.total.count + perfect.terminals, oracle.len());
    for (group, label) in perfect.groups.iter().zip([-1., 0., 1.]) {
        let n = next
            .iter()
            .filter(|(s, v)| s.outcome().is_none() && v.of(s.to_move()) == label)
            .count();
        assert_eq!(group.count, n);
        assert_eq!(group.sum, n as f64 * label);
    }
    for x in &mut oracle {
        *x = ZeroSum(-x.of(0));
    }
    assert_eq!(measure(&cases, &oracle)?.exact, 0);
    oracle.pop();
    assert!(measure(&cases, &oracle).is_err());
    Ok(())
}

#[test]
fn score_all_optimal_actions_and_the_value_in_the_movers_frame() -> Result<()> {
    let cases = dataset(32, 8134)?;
    let mut summary = RootLoss::default();
    for case in &cases {
        let optimal = case.target.info.policy.len();
        let priors = case
            .outcomes
            .iter()
            .map(|&(_, v)| f32::from(v == case.best))
            .collect::<Vec<_>>();
        let value = case.target.info.value.ok_or("missing value")?;
        let previous = summary.entropy;
        summary.observe(case, &case.root.actions, &priors, value)?;
        assert!((summary.entropy - previous - (optimal as f64).ln()).abs() < 1e-12);
        assert!(summary.observe(case, &[], &[], value).is_err());
    }
    assert_eq!(summary.count, cases.len());
    assert_eq!(summary.optimal, cases.len());
    assert_eq!(summary.regret, 0);
    assert_eq!(summary.entropy, summary.cross_entropy);
    assert_eq!(summary.kl, 0.);
    assert_eq!(summary.value.squared, 0.);
    Ok(())
}

#[test]
fn forced_losses_count_toward_values_but_cannot_inflate_move_accuracy() -> Result<()> {
    let mut cases = dataset(2, 7319)?;
    let first = cases.first().ok_or("missing first root")?;
    let mut row = History {
        moves: first.history.clone(),
        values: first.outcomes.clone(),
    };
    for (_, v) in &mut row.values {
        *v = -1;
    }
    assert!(corpus(vec![row.clone()]).is_err());
    let forced = value_panel(vec![row])?.pop().ok_or("missing forced root")?;
    let sign = if forced.root.state.to_move() == 0 {
        1.
    } else {
        -1.
    };
    let mut stats = RootLoss::default();
    let p = vec![1. / forced.outcomes.len() as f32; forced.outcomes.len()];
    stats.observe(&forced, &forced.root.actions, &p, ZeroSum(sign))?;
    assert_eq!(stats.value.count, 1);
    assert_eq!(stats.value.squared, 4.);
    assert_eq!(stats.groups.first().ok_or("loss")?.count, 1);
    assert_eq!(stats.count, 0);
    cases.push(forced);
    let pred = diagnosis::children(&cases)?
        .into_iter()
        .map(|(_, v)| v)
        .collect::<Vec<_>>();
    let report = measure(&cases, &pred)?;
    assert_eq!(report.decisions, 2);
    assert_eq!(report.exact, 2);
    assert_eq!(report.total.count + report.terminals, pred.len());
    Ok(())
}
