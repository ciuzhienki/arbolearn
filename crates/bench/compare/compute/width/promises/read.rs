//! On a fresh deterministic tree, follow a visit leader using the original Q.
use crate::tasks::{Case, Work};
use arbolearn::{
    model::{ModelOutcome, ModelSearch},
    root::{Rule, TreeRule},
    search::{EdgeView, NodeKind, NodeView},
    utility::{Utility, ZeroSum},
};
use std::{fmt::Write, hint::black_box, num::NonZeroU32};

type Edge<'a> = EdgeView<'a, u8, ZeroSum>;
type Node<'a> = NodeView<'a, u8, ZeroSum>;
type View<'a> = ModelOutcome<'a, u8, ZeroSum>;
pub type Tree = ModelSearch<crate::tasks::State, u8, ZeroSum>;

fn live(n: Node<'_>) -> impl Iterator<Item = Edge<'_>> {
    n.edges().filter(|e| e.visits > 0)
}

// Keep the first stored edge at a tie. Stop if a rounded affine tie could hide a nonzero difference. The complete library handles that case.
fn prefer(p: f64, q: f64, old_p: f64, old_q: f64, scale: f64) -> bool {
    if p == old_p {
        return q > old_q;
    }
    if q == old_q {
        return p > old_p;
    }
    let a = scale.mul_add(q, p.ln());
    let b = scale.mul_add(old_q, old_p.ln());
    assert_ne!(a, b, "unresolved affine tie");
    a > b
}

fn best<'a>(n: Node<'a>, view: &View<'_>, score: impl Fn(Edge<'a>) -> f64) -> Option<Edge<'a>> {
    let peak = live(n).map(|e| e.visits).max()?;
    let mut leaders = live(n).filter(|e| e.visits == peak);
    let mut choice = leaders.next()?;
    let Some(next) = leaders.next() else {
        return Some(choice);
    };
    let scale = view.standardized_scale(peak);
    let mut q = score(choice);
    for e in std::iter::once(next).chain(leaders) {
        let x = score(e);
        if prefer(e.prior, x, choice.prior, q, scale) {
            choice = e;
            q = x;
        }
    }
    Some(choice)
}

fn reply<'a>(node: Node<'a>, view: &View<'_>) -> Option<Edge<'a>> {
    let NodeKind::Decision(who) = node.kind() else {
        return None;
    };
    best(node, view, |e| e.value().unwrap().of(who))
}

fn line(edge: Edge<'_>, view: &View<'_>) -> ZeroSum {
    let node = edge.child.unwrap();
    let child = match reply(node, view) {
        Some(next) => line(next, view),
        None => node.value().unwrap(),
    };
    edge.backup().unwrap().apply(child)
}

pub fn decision(view: &View<'_>) -> u8 {
    best(view.root_node(), view, |e| line(e, view).0)
        .unwrap()
        .action
}

pub fn materialize(tree: &Tree, c: &Case, rich: bool, a: u8) -> (Vec<u8>, Work) {
    let view = tree.outcome();
    let mut node = view.root_node().edge(a).unwrap().child.unwrap();
    let mut path = vec![a];
    let mut work = Work::default();
    while let Some(next) = reply(node, &view) {
        path.push(next.action);
        node = next.child.unwrap();
    }
    if let Some(&s) = tree.node_handle(node) {
        let _ = c.forecast(s, rich, &mut work, Some(&mut path));
    }
    assert_eq!(path.len(), 16);
    (path, work)
}

fn prior_line(out: &View<'_>, a: u8) -> f64 {
    let mut node = out.root_node();
    let mut total = 0.;
    for action in out.variation(a, usize::MAX).unwrap() {
        let e = node.edge(action).unwrap();
        let step = e.backup().unwrap();
        assert_eq!(step.discount, 1.);
        total += step.reward.0;
        node = e.child.unwrap();
    }
    assert_eq!(node.visits(), 0);
    total + node.value().unwrap().0
}

fn dump(node: Node<'_>, text: &mut String) {
    for e in live(node) {
        write!(
            text,
            "{:x}{:02x}{:016x}",
            e.action,
            e.visits,
            e.value().unwrap().0.to_bits()
        )
        .unwrap();
        dump(e.child.unwrap(), text);
    }
}

fn kept() -> TreeRule {
    TreeRule {
        keep_prediction: true,
        ..Rule::GREEDY.into()
    }
}

pub fn keep_n(out: &View<'_>) -> u8 {
    let branches = out.revalue(kept()).unwrap();
    let choice = best(out.root_node(), out, |e| {
        branches
            .iter()
            .find(|b| b.action == e.action)
            .unwrap()
            .value
            .0
    })
    .unwrap()
    .action;
    black_box(choice)
}

// Columns O, P, E, G, K, V. Emit raw empirical bits for near ties.
// Scoring and the tree trace are outside the candidate's timed path.
pub fn audit(out: &View<'_>, native: u8, p: u8, k: u8, empirical: bool) -> String {
    let columns = out
        .revalue_many([
            TreeRule::empirical(NonZeroU32::MAX),
            Rule::GREEDY.into(),
            kept(),
        ])
        .unwrap();
    let mut trace = String::new();
    let mut store = Vec::new();
    let mut roots = Vec::new();
    for e in live(out.root_node()) {
        let b = columns.iter().find(|r| r.action == e.action).unwrap();
        assert_eq!(e.visits, b.visits);
        assert_eq!(e.prior, b.prior);
        let [mean, greedy, keep] = b.values;
        let old = e.value().unwrap().0;
        if empirical {
            assert!((mean.0 - old).abs() < 2e-12);
        }
        let q = [
            old,
            line(e, out).0,
            mean.0,
            greedy.0,
            keep.0,
            prior_line(out, e.action),
        ];
        roots.push(format!("{:x}{:016x}", e.action, mean.0.to_bits()));
        store.push((e.action, q));
    }
    let mut picks = String::new();
    for i in 0..6 {
        let score = |e: Edge<'_>| store.iter().find(|x| x.0 == e.action).unwrap().1[i];
        let n = best(out.root_node(), out, score).unwrap().action;
        let q = store
            .iter()
            .reduce(|a, b| if a.1[i] >= b.1[i] { a } else { b })
            .unwrap()
            .0;
        match i {
            0 => assert_eq!(n, native),
            1 => assert_eq!(n, p),
            4 => assert_eq!(n, k),
            _ => {}
        }
        write!(picks, "{n:x}{q:x}").unwrap();
    }
    dump(out.root_node(), &mut trace);
    format!("{picks} {} {trace}", roots.join(""))
}
