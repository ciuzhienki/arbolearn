//! Price continuing the same tree from 32 to 128 visits. See docs/performance/budget/calibration.md.

use super::{CAP, Result, TASKS, Task, audit, tasks::GAMMA};
use arbolearn::{
    model::ModelSearch,
    rl::planning::{FiniteModel, Measured},
    rng::Rng,
    root::Branch,
    search::NodeKind,
};
use std::{hint::black_box, io::Write, time::Instant};

type Tree = ModelSearch<usize, usize, f64>;
const PREFIX: u32 = 32;

#[derive(Default, Clone, Copy)]
struct Parts {
    u: f64,
    d: f64,
    l: f64,
    h: f64,
    q: f64,
    prior: f64,
    error: f64,
}

#[derive(Clone, Copy)]
struct View {
    rival: usize,
    gap: Parts,
    worst: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum Read {
    Fold,
    Root,
}

fn mark(u: f64, q: f64) -> usize {
    usize::from(u > 2. * q.max(0.))
}

impl Read {
    fn cell(self, gap: Parts) -> usize {
        match self {
            Self::Fold => usize::from(gap.d > 0.) + 2 * usize::from(gap.l > 0.),
            Self::Root => mark(gap.u, gap.q),
        }
    }

    fn inspect(self, tree: &Tree) -> Result<View> {
        let out = tree.outcome();
        let played = out.played_action().ok_or("missing recommendation")?;
        let mut chosen = None;
        let mut rival = None::<(usize, Parts)>;
        let mut worst = 0_f64;
        let mut error = 0_f64;
        let mut add = |slot, x: Parts| {
            worst = worst.min(x.l);
            error = error.max(x.error);
            if slot == played {
                chosen = Some(x);
            } else if rival.is_none_or(|(b, p)| x.q > p.q || (x.q == p.q && slot < b)) {
                rival = Some((slot, x));
            }
        };
        match self {
            Self::Fold => {
                for r in fold(tree)? {
                    add(r.action, r.value);
                }
            }
            Self::Root => {
                for edge in out.allowed_edges().filter(|e| e.visits > 0) {
                    let q = edge.value().ok_or("missing root Q")?;
                    let u = match edge.child.and_then(|n| n.evaluation()) {
                        Some(v) => edge.backup().ok_or("missing root backup")?.apply(v),
                        None => q,
                    };
                    add(
                        edge.action,
                        Parts {
                            u,
                            q,
                            ..Parts::default()
                        },
                    );
                }
            }
        }
        let a = chosen.ok_or("unvisited action")?;
        let (rival, b) = rival.ok_or("missing rival")?;
        let gap = Parts {
            u: a.u - b.u,
            q: a.q - b.q,
            d: a.d - b.d,
            l: a.l - b.l,
            h: a.h - b.h,
            error,
            ..Parts::default()
        };
        Ok(View { rival, gap, worst })
    }
}

type Row = Branch<usize, Parts>;

// Use the original discount, prediction mass and chance weights. D includes
// unseen moves. L is the allocation loss only within visited support.
fn fold(tree: &Tree) -> Result<Vec<Row>> {
    tree.outcome()
        .try_fold_edges(|edge, children: &[Row]| -> Result<Parts> {
            let q = edge.value().ok_or("missing edge value")?;
            let mut x = Parts {
                prior: edge.prior,
                q,
                u: q,
                ..Parts::default()
            };
            if children.is_empty() {
                return Ok(x);
            }
            let node = edge.child.ok_or("missing node")?;
            let step = edge.backup().ok_or("missing step")?;
            let v = node.evaluation().ok_or("missing prediction")?;
            x.u = step.apply(v);
            let count = node.visits() as f64 + 1.;
            let chance = node.kind() == NodeKind::Chance;
            let peak = children
                .iter()
                .map(|b| b.value.u)
                .fold(f64::NEG_INFINITY, f64::max);
            let mass = children.iter().map(|b| b.value.prior).sum::<f64>();
            if chance && mass <= 0. {
                return Err("empty sampled chance law".into());
            }
            for b in children {
                let y = b.value;
                x.error = x.error.max(y.error);
                if chance {
                    let w = step.discount * ((1. - 1. / count) * (y.prior / mass));
                    x.d += w * y.d;
                    x.l += w * y.l;
                    x.h += w * (y.h + (y.u - v));
                } else {
                    let w = step.discount * (b.visits as f64 / count);
                    x.d += w * (y.d + (peak - v));
                    x.l += w * (y.l + (y.u - peak));
                    x.h += w * y.h;
                }
            }
            let err = (x.u + x.d + x.l + x.h - q).abs();
            if !err.is_finite() || err > 1e-9 || x.l > 0. {
                return Err("inconsistent prefix backup".into());
            }
            x.error = x.error.max(err);
            Ok(x)
        })
}

#[derive(Default)]
struct Total {
    gain: f64,
    rows: usize,
}

#[derive(Default)]
struct Calibration {
    all: Total,
    cells: [Total; 4],
}

#[derive(Default, Clone, Copy)]
struct Gate {
    mask: u8,
    rate: f64,
}

impl Calibration {
    fn add(&mut self, cell: usize, gain: f64, rows: usize) -> Result<()> {
        let group = self.cells.get_mut(cell).ok_or("unknown group")?;
        for t in [&mut self.all, group] {
            t.gain += gain;
            t.rows += rows;
        }
        Ok(())
    }

    fn finish(self) -> Gate {
        let mut gate = Gate::default();
        let mut rows = 0;
        for (i, t) in self.cells.iter().enumerate() {
            if t.gain * self.all.rows as f64 > self.all.gain * t.rows as f64 {
                gate.mask |= 1 << i;
                rows += t.rows;
            }
        }
        if self.all.rows > 0 {
            gate.rate = rows as f64 / self.all.rows as f64;
        }
        gate
    }
}

impl Gate {
    fn buy(self, cell: usize) -> bool {
        self.mask & (1 << cell) != 0
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct End {
    action: usize,
    rows: usize,
}

struct Live {
    root: usize,
    width: usize,
    model: Measured<FiniteModel>,
}

#[derive(Clone, Copy)]
enum Arm {
    Prefix,
    Full,
    Coin(bool),
    Inspect(Read, Gate),
}

impl Live {
    fn start(&mut self) -> Result<Tree> {
        let Self { root, width, model } = self;
        model.take_counts();
        audit::begin(model, *root, *width, audit::schedule(CAP), None)
    }

    fn end(&self, tree: &Tree) -> Result<End> {
        let action = tree
            .outcome()
            .played_action()
            .ok_or("missing recommendation")?;
        Ok(End {
            action,
            rows: self.model.counts().recurrent_rows,
        })
    }

    fn deploy(&mut self, arm: Arm) -> Result<End> {
        let mut tree = self.start()?;
        let budget = match arm {
            Arm::Prefix | Arm::Coin(false) => PREFIX,
            Arm::Full | Arm::Coin(true) => CAP,
            Arm::Inspect(read, gate) => {
                audit::advance(&mut tree, &mut self.model, PREFIX)?;
                if !gate.buy(read.cell(read.inspect(&tree)?.gap)) {
                    return self.end(&tree);
                }
                CAP
            }
        };
        audit::advance(&mut tree, &mut self.model, budget)?;
        self.end(&tree)
    }

    fn time(&mut self, seed: u64, arms: [(Arm, End); 4]) -> Result<[[u128; 4]; 4]> {
        let mut costs = [[0; 4]; 4];
        let mut order = [0, 1, 2, 3];
        order.rotate_left((seed % 4) as usize);
        for round in 0..=4 {
            for i in order {
                let &(arm, expected) = arms.get(i).ok_or("invalid arm")?;
                let t = Instant::now();
                let actual = black_box(self.deploy(black_box(arm))?);
                let ns = t.elapsed().as_nanos();
                if actual != expected {
                    return Err("divergent deployment".into());
                }
                if round > 0 {
                    *costs
                        .get_mut(i)
                        .and_then(|v| v.get_mut(round - 1))
                        .ok_or("invalid slot")? = ns;
                }
            }
            if round > 0 {
                order.rotate_left(1)
            }
        }
        Ok(costs)
    }
}

fn gap(values: &[f64], a: usize, b: usize) -> Result<f64> {
    Ok(*values.get(a).ok_or("invalid action")? - *values.get(b).ok_or("invalid rival")?)
}

fn probe(tree: &Tree, read: Read) -> Result<u128> {
    let t = Instant::now();
    black_box(read.inspect(black_box(tree))?);
    Ok(t.elapsed().as_nanos())
}

struct Study {
    task: Task,
    trust: f64,
    read: Read,
    gate: Gate,
}

impl Study {
    fn trace(
        &self,
        panel: u64,
        seed: u64,
        coin: bool,
        out: &mut impl Write,
    ) -> Result<(usize, f64, usize)> {
        let t = self.task.trial(seed)?;
        let model = FiniteModel::with_policy(&t.fitted, GAMMA, &t.critic, &t.priors(self.trust))?;
        let mut live = Live {
            root: t.root,
            width: t.fitted.actions(),
            model: Measured::new(model),
        };
        let mut tree = live.start()?;
        audit::advance(&mut tree, &mut live.model, 8)?;
        let early = live.end(&tree)?.action;
        audit::advance(&mut tree, &mut live.model, PREFIX)?;
        let prefix = live.end(&tree)?;
        let counts = live.model.counts();
        let view = Read::Fold.inspect(&tree)?;
        let scan = Read::Root.inspect(&tree)?;
        let p = view.gap;
        let rival = view.rival;
        if scan.rival != rival
            || scan.gap.q != p.q
            || scan.gap.u != p.u
            || (p.u - gap(&t.forecast, prefix.action, rival)?).abs() > 1e-9
            || (self.task == Task::Contracts
                && (view.worst != 0. || tree.outcome().allowed_edges().any(|e| e.visits != 4)))
        {
            return Err("inconsistent root or continuation".into());
        }
        let mut one = [0; 4];
        let mut fold = [0; 4];
        for (i, (a, b)) in one.iter_mut().zip(&mut fold).enumerate() {
            if self.read == Read::Fold {
                *a = probe(&tree, self.read)?;
            } else if i % 2 == 0 {
                *a = probe(&tree, self.read)?;
                *b = probe(&tree, Read::Fold)?;
            } else {
                *b = probe(&tree, Read::Fold)?;
                *a = probe(&tree, self.read)?;
            }
        }
        if live.model.counts() != counts {
            return Err("extra inference".into());
        }
        let cell = self.read.cell(p);
        let buy = self.gate.buy(cell);
        audit::advance(&mut tree, &mut live.model, CAP)?;
        let full = live.end(&tree)?;
        drop(tree);
        let lift = |v: &[f64]| gap(v, full.action, prefix.action);
        let proxy = lift(&t.verifier)?;
        let (truth, times) = if panel == 0 {
            (String::new(), [[0; 4]; 4])
        } else {
            let arms = [
                (Arm::Prefix, prefix),
                (Arm::Full, full),
                (Arm::Coin(coin), if coin { full } else { prefix }),
                (
                    Arm::Inspect(self.read, self.gate),
                    if buy { full } else { prefix },
                ),
            ];
            let times = live.time(seed, arms)?;
            (lift(&t.truth)?.to_string(), times)
        };
        write!(
            out,
            "{:?},{panel},{seed},{early},{},{},{rival},{},{},",
            self.task, prefix.action, full.action, prefix.rows, full.rows
        )?;
        write!(
            out,
            "{},{},{},{},{},{},{proxy},{truth},",
            p.u, p.d, p.l, p.h, p.q, p.error
        )?;
        let Gate { mask, rate } = self.gate;
        write!(out, "{mask},{rate},{},{}", u8::from(coin), u8::from(buy))?;
        for ns in one
            .into_iter()
            .chain(fold.into_iter().filter(|_| self.read == Read::Root))
            .chain(times.into_iter().flatten())
        {
            write!(out, ",{ns}")?;
        }
        writeln!(out)?;
        let cost = full.rows.checked_sub(prefix.rows).ok_or("negative work")?;
        Ok((cell, proxy, cost))
    }
}

pub(super) fn run(mode: Option<&str>) -> Result<()> {
    let (read, train, panels) = match mode {
        Some("fold") => (Read::Fold, 520000..520127, [9110000, 9111000]),
        Some("root") => (Read::Root, 9120000..9122048, [9123000, 9124000]),
        _ => return Err("expected --continuation fold or root".into()),
    };
    let mut out = std::io::stdout().lock();
    write!(
        out,
        "task,panel,seed,a8,a32,a128,rival,r32,r128,u,d,l,h,q,error,proxy,truth,mask,rate,coin,gate"
    )?;
    for arm in ["probe", "fold", "prefix", "full", "coin", "gate"] {
        if arm != "fold" || read == Read::Root {
            for i in 0..4 {
                write!(out, ",{arm}{i}")?;
            }
        }
    }
    writeln!(out)?;
    let mut rng = Rng::new(0x3cdf_d64a_5813_944f);
    for task in TASKS {
        let mut study = Study {
            task,
            trust: task.trust(510000..510064)?,
            read,
            gate: Gate::default(),
        };
        let mut fit = Calibration::default();
        for seed in train.clone() {
            let (cell, value, rows) = study.trace(0, seed, false, &mut out)?;
            fit.add(cell, value, rows)?;
        }
        study.gate = fit.finish();
        for panel in panels {
            for seed in panel..panel + 512 {
                study.trace(panel, seed, rng.open01() < study.gate.rate, &mut out)?;
            }
        }
    }
    Ok(())
}

#[test]
fn pressure_needs_a_shrinking_positive_lead() {
    for gap in [-2., 0., 2.] {
        assert_eq!(mark(gap, gap), 0);
        assert_eq!(mark(0., gap), 0);
    }
    assert_eq!(mark(2., 1.), 0);
    assert_eq!(mark(2., 1_f64.next_down()), 1);
    assert_eq!(mark(2., -1.), 1);
}

#[test]
fn compare_gain_per_extra_row() -> Result<()> {
    let mut equal = Calibration::default();
    equal.add(0, 2., 10)?;
    equal.add(1, 1., 5)?;
    assert_eq!(equal.finish().mask, 0);
    let mut cheaper = Calibration::default();
    cheaper.add(0, 1., 10)?;
    cheaper.add(1, 1., 5)?;
    let gate = cheaper.finish();
    assert_eq!(gate.mask, 2);
    assert_eq!(gate.rate, 1. / 3.);
    Ok(())
}

#[test]
fn deployment_replays_both_endpoints_without_extra_queries() -> Result<()> {
    for (task, seed) in [
        (Task::Lake, 9123013),
        (Task::Cliff, 9111216),
        (Task::Contracts, 9111132),
        (Task::Contracts, 9123390),
    ] {
        for read in [Read::Fold, Read::Root] {
            for mask in [0, 15] {
                let study = Study {
                    task,
                    read,
                    trust: 1.,
                    gate: Gate { mask, rate: 0.5 },
                };
                study.trace(1, seed, mask == 15, &mut std::io::sink())?;
            }
        }
    }
    Ok(())
}
