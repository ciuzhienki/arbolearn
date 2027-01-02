//! The caller supplies a monotone nanosecond clock. Tests use a counter.
use crate::{Arithmetic, Buffers, Engine, Packed, Result, black_box, require};
use std::fmt::Write;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Endpoint {
    Native,
    Packed,
    Fresh,
}

pub struct Spec {
    engine: Engine,
    endpoint: Endpoint,
    warm: usize,
    repeats: usize,
    calls: usize,
}

impl Spec {
    pub fn parse(
        engine: &str,
        endpoint: &str,
        warm: &str,
        repeats: &str,
        calls: &str,
    ) -> Result<Self> {
        let endpoint = match endpoint {
            "native" => Endpoint::Native,
            "packed" => Endpoint::Packed,
            "fresh" => Endpoint::Fresh,
            _ => return Err("endpoint must be native, packed or fresh".into()),
        };
        let spec = Self {
            engine: Engine::parse(engine)?,
            endpoint,
            warm: warm.parse()?,
            repeats: repeats.parse()?,
            calls: calls.parse()?,
        };
        require(
            spec.calls > 0 && spec.warm.checked_add(spec.repeats).is_some(),
            "invalid repetition counts",
        )?;
        Ok(spec)
    }

    fn samples(
        &self,
        buf: &mut Buffers,
        mut execute: impl FnMut(&mut Buffers) -> Result<()>,
        tick: &mut impl FnMut() -> u128,
    ) -> Result<Vec<u128>> {
        let mut times = Vec::new();
        times.try_reserve_exact(self.warm + self.repeats)?;
        for _ in 0..self.warm + self.repeats {
            let started = tick();
            for _ in 0..self.calls {
                execute(buf)?;
                black_box(&*buf);
            }
            times.push(tick() - started);
        }
        Ok(times)
    }
}

const HEADER: &str = "horizon batch engine endpoint phase repeat calls elapsed_ns
    allocate_ns unpack_ns prepare_ns solve_ns pack_ns
    groups rebuilt scaled retries pairs check64";

pub fn measure(
    input: &Packed,
    spec: Spec,
    mut tick: impl FnMut() -> u128,
) -> Result<(Buffers, String)> {
    // The first row is always a complete, in-memory request with layout delivery.
    let t0 = tick();
    let mut model = input.allocate();
    let mut buf = Buffers::new(input);
    let t1 = tick();
    input.unpack(&mut model);
    let t2 = tick();
    let plan = spec.engine.prepare(&model, input.h)?;
    let t3 = tick();
    buf.solve(input, &model, black_box(&plan))?;
    let t4 = tick();
    buf.deliver(input);
    black_box(&buf);
    let t5 = tick();
    let fingerprint = buf.check(input)?;
    let first_paths = buf.methods.clone();
    let first_work = (buf.work.groups, buf.work.rebuilt);
    let times = if spec.endpoint == Endpoint::Fresh {
        drop(plan);
        spec.samples(
            &mut buf,
            |buf| {
                black_box(input).unpack(&mut model);
                let plan = spec.engine.prepare(&model, input.h)?;
                buf.solve(input, &model, black_box(&plan))?;
                buf.deliver(input);
                drop(plan);
                Ok(())
            },
            &mut tick,
        )?
    } else {
        spec.samples(
            &mut buf,
            |buf| {
                buf.solve(input, &model, black_box(&plan))?;
                if spec.endpoint == Endpoint::Packed {
                    buf.deliver(input);
                }
                Ok(())
            },
            &mut tick,
        )?
    };
    if spec.endpoint == Endpoint::Native {
        buf.deliver(input);
    }
    require(
        buf.check(input)? == fingerprint
            && buf.methods == first_paths
            && (buf.work.groups, buf.work.rebuilt) == first_work,
        "first and final results disagree",
    )?;

    let retries = first_paths
        .iter()
        .filter(|&&p| p == Arithmetic::RepeatedScaled)
        .count();
    let scaled = first_paths
        .iter()
        .filter(|&&p| p == Arithmetic::Scaled)
        .count();
    let pairs = (input.b + retries) * input.h;
    let engine = match spec.engine {
        Engine::Serial => "serial",
        Engine::Four => "four",
    };
    let endpoint = match spec.endpoint {
        Endpoint::Native => "native",
        Endpoint::Packed => "packed",
        Endpoint::Fresh => "fresh",
    };
    let prefix = format!("{}\t{}\t{engine}\t{endpoint}", input.h, input.b);
    let counts = format!(
        "{}\t{}\t{scaled}\t{retries}\t{pairs}\t{fingerprint:016x}",
        first_work.0, first_work.1
    );
    let mut log = HEADER
        .split_ascii_whitespace()
        .collect::<Vec<_>>()
        .join("\t");
    writeln!(log)?;
    writeln!(
        log,
        "{prefix}\tfirst\t0\t1\t{}\t{}\t{}\t{}\t{}\t{}\t{counts}",
        t5 - t0,
        t1 - t0,
        t2 - t1,
        t3 - t2,
        t4 - t3,
        t5 - t4
    )?;
    for (i, elapsed) in times.into_iter().enumerate() {
        let (phase, index) = if i < spec.warm {
            ("warmup", i)
        } else {
            ("sample", i - spec.warm)
        };
        writeln!(
            log,
            "{prefix}\t{phase}\t{index}\t{}\t{elapsed}\tNA\tNA\tNA\tNA\tNA\t{counts}",
            spec.calls
        )?;
    }
    Ok((buf, log))
}
