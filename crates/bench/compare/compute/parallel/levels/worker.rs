//! Full reports and a separate timing channel for three rules on one graph.
#[cfg(level_gpu)]
mod device;
mod image;
#[cfg(level_gpu)]
mod kernel;
#[allow(dead_code)]
mod packed;
mod simulate;
#[cfg(test)]
mod tests;

use image::{Buffers, Number, RULES, Report, Shape};
use packed::Graph;
use std::{
    fmt::Display,
    io::{self, Write},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Plan<'a> {
    backend: &'a str,
    joint: bool,
    repeats: usize,
    parse: u128,
    shape: Shape,
}

fn matches(a: &Report, b: &Report) -> bool {
    a.iter().zip(b).all(|(x, y)| {
        x.best == y.best
            && x.mode == y.mode
            && [(&x.values, &y.values), (&x.q, &y.q), (&x.policy, &y.policy)]
                .into_iter()
                .all(|(l, r)| {
                    l.len() == r.len() && l.iter().zip(r).all(|(u, v)| u.to_bits() == v.to_bits())
                })
    })
}

fn write(report: &Report) -> Result<()> {
    fn line(out: &mut impl Write, values: &[impl Display]) -> io::Result<()> {
        for (i, x) in values.iter().enumerate() {
            if i > 0 {
                write!(out, " ")?;
            }
            write!(out, "{x}")?;
        }
        writeln!(out)
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (rule, row) in RULES.iter().zip(report) {
        writeln!(out, "{}", rule.name())?;
        line(&mut out, &row.values)?;
        line(&mut out, &row.q)?;
        line(&mut out, &row.policy)?;
        line(&mut out, &row.best)?;
        line(&mut out, &row.mode)?;
    }
    Ok(out.flush()?)
}

#[derive(Default)]
struct Setup {
    pack: u128,
    allocation: u128,
    upload: u128,
    input_bytes: usize,
    output_bytes: usize,
}

fn execute<F: Number>(
    graph: &Graph,
    plan: &Plan,
    mut setup: Setup,
    mut run: impl FnMut(&mut Report) -> Result<[u128; 3]>,
) -> Result<()> {
    let t = Instant::now();
    let mut first = std::array::from_fn(|_| graph.output());
    let mut again = std::array::from_fn(|_| graph.output());
    setup.allocation += t.elapsed().as_nanos();
    let d = &plan.shape;
    let levels = d.levels.len() - 1;
    let launches = if plan.backend == "cuda" {
        levels * if plan.joint { 1 } else { 3 }
    } else {
        0
    };
    let schedule = if plan.joint { "joint" } else { "separate" };
    eprintln!(
        "backend\tbits\tschedule\trepeats\tlevels\tstates\tactions\toutcomes\tinput_bytes\toutput_bytes\tlaunches\tparse_ns\tpack_ns\tallocation_ns\tupload_ns"
    );
    eprintln!(
        "{}\t{}\t{schedule}\t{}\t{levels}\t{}\t{}\t{}\t{}\t{}\t{launches}\t{}\t{}\t{}\t{}",
        plan.backend,
        size_of::<F>() * 8,
        plan.repeats,
        d.s,
        d.a,
        d.e,
        setup.input_bytes,
        setup.output_bytes,
        plan.parse,
        setup.pack,
        setup.allocation,
        setup.upload
    );
    eprintln!("call\tsolve_ns\tdownload_ns\tdecode_ns\tverify_ns");
    for k in 0..=plan.repeats {
        let dest = if k == 0 { &mut first } else { &mut again };
        let [solve, download, decode] = run(dest)?;
        let t = Instant::now();
        graph.verify::<F>(dest)?;
        if k > 0 && !matches(&first, &again) {
            return Err(format!("a repeated call changed at iteration {k}").into());
        }
        let verify = t.elapsed().as_nanos();
        eprintln!("{k}\t{solve}\t{download}\t{decode}\t{verify}");
    }
    write(&first)
}

#[cfg(level_gpu)]
trait Value: Number + cubecl::prelude::Float + cubecl::prelude::CubeElement {}
#[cfg(not(level_gpu))]
trait Value: Number {}
impl Value for f32 {}
impl Value for f64 {}

fn resident<F: Value>(graph: &Graph, plan: &Plan) -> Result<()> {
    let d = &plan.shape;
    let t = Instant::now();
    let image = graph.image::<F>()?;
    let pack = t.elapsed().as_nanos();
    let t = Instant::now();
    let mut work = Buffers::<F>::new(d);
    let setup = Setup {
        pack,
        input_bytes: 4 * image.index.len() + size_of::<F>() * image.data.len(),
        output_bytes: 4 * work.picks.len() + size_of::<F>() * work.out.len(),
        allocation: t.elapsed().as_nanos(),
        upload: 0,
    };
    if plan.backend == "simulate" {
        return execute::<F>(graph, plan, setup, |dest| {
            let t = Instant::now();
            simulate::solve(&image, d, &mut work, plan.joint);
            let solve = t.elapsed().as_nanos();
            let t = Instant::now();
            work.unpack(d, dest)?;
            Ok([solve, 0, t.elapsed().as_nanos()])
        });
    }
    #[cfg(not(level_gpu))]
    {
        Err("rebuild with CUDA dependencies to use this backend".into())
    }
    #[cfg(level_gpu)]
    {
        let t = Instant::now();
        let mut gpu = device::Resident::upload(image, work)?;
        let mut setup = setup;
        setup.upload = t.elapsed().as_nanos();
        execute::<F>(graph, plan, setup, |dest| {
            let t = Instant::now();
            gpu.solve(d, plan.joint)?;
            let solve = t.elapsed().as_nanos();
            let t = Instant::now();
            let work = gpu.read()?;
            let download = t.elapsed().as_nanos();
            let t = Instant::now();
            work.unpack(d, dest)?;
            Ok([solve, download, t.elapsed().as_nanos()])
        })
    }
}

fn main() -> Result<()> {
    const USAGE: &str =
        "levels packed|simulate|cuda f32|f64 separate|joint WARM_REPEATS < graph.txt";
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [backend, kind, schedule, count] = args.as_slice() else {
        return Err(USAGE.into());
    };
    if !matches!(backend.as_str(), "packed" | "simulate" | "cuda")
        || !matches!(schedule.as_str(), "separate" | "joint")
        || !matches!(kind.as_str(), "f32" | "f64")
        || (backend == "packed" && (kind != "f64" || schedule != "separate"))
    {
        return Err(USAGE.into());
    }
    let repeats = count.parse()?;
    let text = io::read_to_string(io::stdin().lock())?;
    let t = Instant::now();
    let graph = Graph::parse(&text)?;
    let shape = graph.shape()?;
    let parse = t.elapsed().as_nanos();
    drop(text);
    let plan = Plan {
        backend,
        joint: schedule == "joint",
        repeats,
        parse,
        shape,
    };
    if backend == "packed" {
        execute::<f64>(&graph, &plan, Setup::default(), |dest| {
            let t = Instant::now();
            for (rule, out) in RULES.into_iter().zip(dest) {
                graph.solve_into(rule, out)?;
            }
            Ok([t.elapsed().as_nanos(), 0, 0])
        })
    } else if kind == "f32" {
        resident::<f32>(&graph, &plan)
    } else {
        resident::<f64>(&graph, &plan)
    }
}
