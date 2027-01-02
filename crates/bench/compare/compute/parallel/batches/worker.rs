//! One method and instance in a fresh process. All output files are private scratch.
mod audit;
mod direct;
mod evidence;
#[cfg(batch_gpu)]
mod gpu;
#[allow(dead_code)]
mod image;
#[cfg(batch_gpu)]
mod kernel;
mod model;
#[allow(dead_code)]
mod packed;

use direct::{Direct, Scan, denominator};
use model::{Model, Spec, Variant};
use packed::{Graph, Output, Rule};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub const THREE: &[Rule] = &[Rule::Prior, Rule::Max, Rule::Forward];
pub const ONE: &[Rule] = &[Rule::Max];

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Root {
    value: u64,
    best: u32,
    mode: u32,
}

enum Snapshot {
    Reports(Vec<Output>),
    Direct(Vec<i64>, Vec<usize>),
}

impl Snapshot {
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Direct(v, a), Self::Direct(w, b)) => v == w && a == b,
            (Self::Reports(a), Self::Reports(b)) => {
                a.len() == b.len()
                    && a.iter().zip(b).all(|(x, y)| {
                        x.best == y.best
                            && x.mode == y.mode
                            && [(&x.values, &y.values), (&x.q, &y.q), (&x.policy, &y.policy)]
                                .into_iter()
                                .all(|(p, q)| {
                                    p.len() == q.len()
                                        && p.iter().zip(q).all(|(u, v)| u.to_bits() == v.to_bits())
                                })
                    })
            }
            _ => false,
        }
    }
}

#[derive(Default)]
struct Setup {
    source: Option<model::Rows>,
    approximate: bool,
    model: u128,
    rows: u128,
    normalize: u128,
    pack: u128,
    alloc: u128,
    upload: u128,
    input: usize,
    output: usize,
    roots: usize,
    launches: usize,
}

trait Engine {
    fn invalidate(&mut self) -> Result<()>;
    fn issued(&self) -> usize {
        0
    }

    fn serve(&mut self, roots: &mut [Root]) -> Result<[u128; 3]>;
    fn snapshot(&self) -> Result<Snapshot>;
    fn direct_counts(&self) -> Option<(usize, usize)> {
        None
    }
}

struct Packed<'a> {
    graph: &'a Graph,
    out: Vec<Output>,
    rules: &'static [Rule],
}

impl Engine for Packed<'_> {
    fn invalidate(&mut self) -> Result<()> {
        for report in &mut self.out {
            report.values.fill(1024.);
            report.best.fill(-2);
            report.mode.fill(-2);
        }
        Ok(())
    }

    fn serve(&mut self, roots: &mut [Root]) -> Result<[u128; 3]> {
        let t = Instant::now();
        for (&rule, report) in self.rules.iter().zip(&mut self.out) {
            self.graph.solve_into(rule, report)?;
        }
        let solve = t.elapsed().as_nanos();
        let t = Instant::now();
        for (part, row) in roots
            .chunks_mut(roots.len() / self.rules.len())
            .zip(&self.out)
        {
            if row.best.contains(&-2) || row.mode.contains(&-2) || row.values.contains(&1024.) {
                return Err("state was not rewritten".into());
            }
            for (i, x) in part.iter_mut().enumerate() {
                *x = Root {
                    value: row.values[i].to_bits(),
                    best: row.best[i] as u32,
                    mode: row.mode[i] as u32,
                };
            }
        }
        Ok([solve, t.elapsed().as_nanos(), 0])
    }

    fn snapshot(&self) -> Result<Snapshot> {
        Ok(Snapshot::Reports(
            self.out
                .iter()
                .map(|x| Output {
                    values: x.values.clone(),
                    q: x.q.clone(),
                    policy: x.policy.clone(),
                    best: x.best.clone(),
                    mode: x.mode.clone(),
                })
                .collect(),
        ))
    }
}

struct Inventory<'a> {
    model: &'a Model,
    dp: Direct,
    scan: Scan,
}

impl Engine for Inventory<'_> {
    fn invalidate(&mut self) -> Result<()> {
        self.dp.values.fill(i64::MAX);
        self.dp.slots.fill(usize::MAX);
        Ok(())
    }

    fn serve(&mut self, roots: &mut [Root]) -> Result<[u128; 3]> {
        let t = Instant::now();
        self.dp.solve(self.model, self.scan);
        let solve = t.elapsed().as_nanos();
        let t = Instant::now();
        if self.dp.slots.contains(&usize::MAX) || self.dp.values.contains(&i64::MAX) {
            return Err("direct state was not rewritten".into());
        }
        let scale = denominator(self.model, self.model.spec.horizon) as f64;
        for (i, x) in roots.iter_mut().enumerate() {
            let value = self.dp.values[i] as f64 / scale;
            let slot = self.dp.slots[i] as u32;
            *x = Root {
                value: value.to_bits(),
                best: slot,
                mode: slot,
            };
        }
        Ok([solve, t.elapsed().as_nanos(), 0])
    }

    fn snapshot(&self) -> Result<Snapshot> {
        Ok(Snapshot::Direct(
            self.dp.values.clone(),
            self.dp.slots.clone(),
        ))
    }

    fn direct_counts(&self) -> Option<(usize, usize)> {
        Some((self.dp.actions, self.dp.branches))
    }
}

fn measure(model: &Model, rules: &[Rule], mut setup: Setup, mut engine: impl Engine) -> Result<()> {
    let t = Instant::now();
    let mut roots = vec![Root::default(); model.spec.roots * rules.len()];
    let mut first = roots.clone();
    let mut snapshot = None;
    setup.alloc += t.elapsed().as_nanos();
    println!(
        "setup\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        setup.model,
        setup.rows,
        setup.normalize,
        setup.pack,
        setup.alloc,
        setup.upload,
        setup.input,
        setup.output,
        setup.roots,
        setup.launches
    );
    let mut work = None;
    for i in 0..10 {
        let reset = if i > 0 {
            let start = Instant::now();
            engine.invalidate()?;
            roots.fill(Root {
                value: 1024f64.to_bits(),
                best: u32::MAX,
                mode: u32::MAX,
            });
            start.elapsed().as_nanos()
        } else {
            0
        };
        let t = Instant::now();
        let [solve, collect, download] = engine.serve(&mut roots)?;
        let elapsed = t.elapsed().as_nanos();
        let issued = engine.issued();
        if issued != setup.launches {
            return Err("level call count changed".into());
        }
        let t = Instant::now();
        if i == 0 {
            first.copy_from_slice(&roots);
            work = engine.direct_counts();
        } else if first != roots || work != engine.direct_counts() {
            let raw = setup.source.take().unwrap_or_else(|| model.rows());
            evidence::emit(&raw, rules, &roots, &engine.snapshot()?)?;
            return Err("root report or work changed".into());
        }
        let check = t.elapsed().as_nanos();
        let (copy, compare) = if i == 0 || i == 9 {
            let t = Instant::now();
            let full = engine.snapshot()?;
            let copy = t.elapsed().as_nanos();
            let t = Instant::now();
            if let Some(prev) = &snapshot {
                if !Snapshot::same(prev, &full) {
                    let raw = setup.source.take().unwrap_or_else(|| model.rows());
                    evidence::emit(&raw, rules, &roots, &full)?;
                    return Err("full report changed".into());
                }
                drop(full);
            } else {
                snapshot = Some(full);
            }
            (copy, t.elapsed().as_nanos())
        } else {
            (0, 0)
        };
        println!(
            "call\t{i}\t{elapsed}\t{solve}\t{collect}\t{download}\t{check}\t{copy}\t{compare}\t{reset}\t{issued}"
        );
    }
    drop(engine);
    let t = Instant::now();
    audit::inspect(
        model,
        rules,
        &first,
        snapshot.as_ref().ok_or("missing snapshot")?,
        setup.approximate,
        setup.source,
        work,
    )?;
    println!("audit\t{}", t.elapsed().as_nanos());
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [method, key, n, w, h, v] = args.as_slice() else {
        return Err("method key roots width days variant".into());
    };
    let spec = Spec {
        roots: n.parse()?,
        width: w.parse()?,
        horizon: h.parse()?,
        seed: u64::from_str_radix(key, 16)?,
        variant: match v.as_str() {
            "base" => Variant::Base,
            "mirror" => Variant::Mirror,
            "shift" => Variant::Shift,
            "split" => Variant::Split,
            _ => return Err("unknown variant".into()),
        },
    };
    let t = Instant::now();
    let model = Model::new(spec)?;
    let mut setup = Setup {
        model: t.elapsed().as_nanos(),
        approximate: method.ends_with("32"),
        ..Setup::default()
    };
    let rules = match method.as_str() {
        "full" | "points" => {
            let t = Instant::now();
            let engine = Inventory {
                model: &model,
                dp: Direct::new(&model),
                scan: if method == "full" {
                    Scan::Full
                } else {
                    Scan::Breakpoints
                },
            };
            setup.alloc = t.elapsed().as_nanos();
            return measure(&model, ONE, setup, engine);
        }
        "pack3" | "sep64" | "joint64" | "sep32" | "joint32" => THREE,
        "pack1" | "max32" | "max64" => ONE,
        _ => return Err("unknown method".into()),
    };
    let t = Instant::now();
    let rows = model.rows();
    setup.rows = t.elapsed().as_nanos();
    let t = Instant::now();
    let graph = rows.pack()?;
    setup.source = Some(rows);
    setup.normalize = t.elapsed().as_nanos();
    if method.starts_with("pack") {
        let t = Instant::now();
        let engine = Packed {
            graph: &graph,
            out: rules.iter().map(|_| graph.output()).collect(),
            rules,
        };
        setup.alloc = t.elapsed().as_nanos();
        return measure(&model, rules, setup, engine);
    }
    #[cfg(batch_gpu)]
    {
        let joint = method.starts_with("joint");
        if method.ends_with("32") {
            gpu::run::<f32>(&model, &graph, rules, joint, setup)
        } else {
            gpu::run::<f64>(&model, &graph, rules, joint, setup)
        }
    }
    #[cfg(not(batch_gpu))]
    Err("worker has no CUDA backend".into())
}
