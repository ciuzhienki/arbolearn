//! CPU control and full-table verifier for packed independent chains.
#[path = "../../horizons/enclose.rs"]
pub mod enclose;
#[path = "../../horizons/metrics.rs"]
pub mod metrics;
#[path = "../../chains/serial.rs"]
pub mod serial;

mod layout;
mod quality;
#[cfg(test)]
mod tests;
mod timing;

use layout::{Model, Packed};
use serial::{
    Arithmetic, Chain, Decision, Row,
    four::{Batch, Work},
};
use std::{
    env,
    hint::black_box,
    io::{self, Write},
    path::Path,
    process::ExitCode,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn require(ok: bool, msg: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(msg.into()) }
}

#[derive(Clone, Copy, Debug)]
enum Engine {
    Serial,
    Four,
}

impl Engine {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "serial" => Ok(Self::Serial),
            "four" => Ok(Self::Four),
            _ => Err("engine must be serial or four".into()),
        }
    }
    fn prepare(self, model: &Model, h: usize) -> Result<Plan<'_>> {
        match self {
            Self::Serial => Ok(Plan::Serial(
                model
                    .rows
                    .chunks_exact(h)
                    .map(Chain::new)
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|e| format!("scalar preparation {e:?}"))?,
            )),
            Self::Four => Ok(Plan::Four(
                Batch::new(&model.rows, h).map_err(|e| format!("batch preparation {e:?}"))?,
            )),
        }
    }
}

enum Plan<'a> {
    Serial(Vec<Chain<'a>>),
    Four(Batch<'a>),
}

struct Buffers {
    native: Vec<[Decision; 2]>,
    methods: Vec<Arithmetic>,
    wire: Vec<f64>,
    work: Work,
}

impl Buffers {
    fn new(input: &Packed) -> Self {
        let n = input.b * input.h;
        Self {
            native: vec![[Decision::default(); 2]; n],
            methods: vec![Arithmetic::Prepared; input.b],
            wire: vec![0.; n * 6],
            work: Work::default(),
        }
    }

    fn solve(&mut self, input: &Packed, model: &Model, plan: &Plan<'_>) -> Result<()> {
        self.work = match plan {
            Plan::Serial(chains) => {
                for (i, (chain, dst)) in chains
                    .iter()
                    .zip(self.native.chunks_exact_mut(input.h))
                    .enumerate()
                {
                    self.methods[i] = chain
                        .solve(model.terminal[i], dst)
                        .map_err(|e| format!("chain {i} {e:?}"))?;
                }
                Work::default()
            }
            Plan::Four(batch) => batch
                .solve(&model.terminal, &mut self.native, &mut self.methods)
                .map_err(|e| format!("batch solve {e:?}"))?,
        };
        Ok(())
    }

    fn deliver(&mut self, input: &Packed) {
        input.encode(&self.native, &mut self.wire);
    }

    fn check(&self, input: &Packed) -> Result<u64> {
        // A deterministic repeat check. Archive digests belong to the collector.
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for row in self.wire.chunks_exact(6 * input.b) {
            require(
                row[..4 * input.b].iter().all(|x| x.is_finite())
                    && row[4 * input.b..].iter().all(|p| (0.0..=1.).contains(p)),
                "invalid CPU table",
            )?;
            for v in row {
                hash = (hash ^ v.to_bits()).wrapping_mul(0x100_0000_01b3);
            }
        }
        Ok(hash)
    }
}

fn solve(input: &Packed, engine: Engine) -> Result<Buffers> {
    let mut model = input.allocate();
    input.unpack(&mut model);
    let plan = engine.prepare(&model, input.h)?;
    let mut buffers = Buffers::new(input);
    buffers.solve(input, &model, &plan)?;
    buffers.deliver(input);
    buffers.check(input)?;
    Ok(buffers)
}

const USAGE: &str = "solve H B ROWS TAIL ENGINE OUT | verify H B ROWS TAIL INITIAL TABLE | bench H B ROWS TAIL ENGINE ENDPOINT WARMUP REPEATS CALLS OUT";

fn run(args: &[String]) -> Result<()> {
    let [mode, h, b, rows, tail, rest @ ..] = args else {
        return Err(USAGE.into());
    };
    let input = Packed::read(h.parse()?, b.parse()?, Path::new(rows), Path::new(tail))?;
    input.validate()?;
    match (mode.as_str(), rest) {
        ("solve", [engine, out]) => {
            let buffers = solve(&input, Engine::parse(engine)?)?;
            layout::save(Path::new(out), &buffers.wire)
        }
        ("verify", [initial, table]) => {
            let mass = layout::load(Path::new(initial), input.b)?;
            let data = layout::load(Path::new(table), input.h * input.b * 6)?;
            let mut dst = io::BufWriter::new(io::stdout().lock());
            let status = quality::verify(&input, &mass, &data, &mut dst);
            dst.flush()?;
            status
        }
        ("bench", [engine, endpoint, warm, repeats, calls, out]) => {
            let spec = timing::Spec::parse(engine, endpoint, warm, repeats, calls)?;
            let clock = Instant::now();
            let (buffers, log) = timing::measure(&input, spec, || clock.elapsed().as_nanos())?;
            layout::save(Path::new(out), &buffers.wire)?;
            io::stdout().lock().write_all(log.as_bytes())?;
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}

fn main() -> ExitCode {
    match run(&env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("host failed with {error}");
            ExitCode::FAILURE
        }
    }
}
