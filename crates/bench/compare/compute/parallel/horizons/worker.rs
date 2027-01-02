//! Deterministic model generation and work accounting, independent of elapsed time.
pub mod enclose;
pub mod generator;
#[cfg(reveal)]
pub mod holdout;
pub mod metrics;
#[path = "../chains/serial.rs"]
pub mod serial;
pub mod shooting;

use std::fs::File;
use std::io::{self, BufRead, BufWriter, Write};

use metrics::{Reference, execute, ranges, verify};
use shooting::{Rule, Start, solve};
use std::path::Path;

type Sink = BufWriter<File>;

fn table(output: &Path, name: &str, columns: &str) -> io::Result<Sink> {
    let file = File::create_new(output.join(format!("{name}.tsv")))?;
    let mut out = BufWriter::with_capacity(131072, file);
    writeln!(
        out,
        "label\tfamily\thorizon\tinverse\t{}",
        columns
            .split_ascii_whitespace()
            .collect::<Vec<_>>()
            .join("\t")
    )?;
    Ok(out)
}

#[derive(Clone, Copy)]
struct Plan {
    rule: Rule,
    start: Start,
    stride: usize,
    rounds: usize,
}

fn plan(line: &str, h: usize) -> Plan {
    let mut parts = line.split_ascii_whitespace();
    let rule = match parts.next().unwrap() {
        "Newton" => Rule::Newton,
        "Posterior" => Rule::Posterior,
        "Midpoint" => Rule::Midpoint,
        "Jacobi" => Rule::Jacobi,
        _ => panic!("unknown rule"),
    };
    let start = match parts.next().unwrap() {
        "Zero" => Start::Zero,
        "Terminal" => Start::Terminal,
        "Prior" => Start::Prior,
        _ => panic!("unknown start"),
    };
    let stride = parts.next().unwrap().parse::<usize>().unwrap();
    let rounds = parts.next().unwrap().parse::<usize>().unwrap();
    assert!(
        parts.next().is_none()
            && stride.is_power_of_two()
            && stride < h
            && rounds < h / stride
            && h / stride <= 256
    );
    Plan {
        rule,
        start,
        stride,
        rounds,
    }
}

fn model(family: u8, seed: u64, h: usize, inverse: u32) -> (Vec<[serial::Row; 2]>, [f64; 2], f64) {
    assert!(matches!(inverse, 4 | 64) && matches!(h, 128 | 512 | 2048));
    let penalty = 1. / f64::from(inverse);
    #[cfg(reveal)]
    if family == 2 {
        return holdout::model(family, seed, h, penalty);
    }
    generator::model(family, seed, h, penalty)
}

const MODEL: &str = "prior immediate myopic serial hard reversals serial_ties path serial_error
    reference_value_bound reference_return_bound reference_strict reference_policy";
const PLAN: &str =
    "rule start stride rounds passes depth pairs slope_rows derivatives products tangents
    corrections shifts prior_rows prior_compositions compositions applications
    offset_compositions offset_applications offset_additions
    value_error gap_error probability_error changed ties worst_gap
    gain loss loss_time loss_state near remaining root regret greedy_delta mode_delta
    readout plain weighted signed
    value_bound execution_bound gap_bound probability_ok uncertain strict policy";

fn main() -> io::Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .expect("expected an output directory");
    let mut baselines = table(Path::new(&path), "models", MODEL)?;
    let mut runs = table(Path::new(&path), "plans", PLAN)?;
    let mut lines = io::stdin().lock().lines();
    let mut total = 0;
    while let Some(line) = lines.next() {
        let line = line?;
        let mut fields = line.split_ascii_whitespace();
        let label: usize = fields.next().unwrap().parse().unwrap();
        let family: u8 = fields.next().unwrap().parse().unwrap();
        let seed: u64 = fields.next().unwrap().parse().unwrap();
        let h: usize = fields.next().unwrap().parse().unwrap();
        let inverse: u32 = fields.next().unwrap().parse().unwrap();
        let n: usize = fields.next().unwrap().parse().unwrap();
        assert!(fields.next().is_none() && n > 0);
        let key = format!("{label}\t{family}\t{h}\t{inverse}");
        let (rows, terminal, initial) = model(family, seed, h, inverse);
        let base = Reference::new(&rows, terminal, initial);
        let [prior, myopic, soft, serial, optimal] = base.payoff;
        writeln!(
            baselines,
            "{key}\t{prior}\t{myopic}\t{soft}\t{serial}\t{optimal}\t{}\t{}\t{:?}\t{}\t{}\t{}\t{}\t{}",
            base.changes,
            base.ties,
            base.path,
            base.serial_error,
            base.serial_value_bound,
            base.serial_return_bound,
            u8::from(base.serial_strict),
            u8::from(base.serial_return)
        )?;
        total += 1;
        for _ in 0..n {
            let Plan {
                rule,
                start,
                stride,
                rounds,
            } = plan(&lines.next().unwrap()?, h);
            let out = solve(&rows, terminal, stride, rounds, rule, start);
            let work = out.work;
            let m = h / stride;
            let tree = 2 * m.ilog2() as usize - 1;
            let depth = stride
                + tree
                + 1
                + usize::from(start == Start::Prior) * (stride + tree)
                + rounds * (stride + if rule == Rule::Jacobi { 1 } else { tree + 2 });
            let passes = (work.pairs + work.prior_rows / 2) / h;
            let err = execute(&rows, terminal, initial, &base, &out.decisions);
            let proof = verify(&rows, terminal, &out.decisions, &err);
            let span = ranges(&rows, &out.residual);
            let eps = 1e-8;
            assert!(err.value <= span.readout + eps && err.gain.max(err.loss) <= span.signed + eps);
            assert!(
                span.signed <= span.weighted + eps
                    && span.weighted <= span.plain + eps
                    && span.plain <= span.readout + eps
            );
            write!(
                runs,
                "{key}\t{rule:?}\t{start:?}\t{stride}\t{rounds}\t{passes}\t{depth}"
            )?;
            for count in [
                work.pairs,
                work.slope_rows,
                work.derivatives,
                work.products,
                work.tangents,
                work.corrections,
                work.shifts,
                work.prior_rows,
                work.prior_compositions,
                work.compositions,
                work.applications,
                work.offset_compositions,
                work.offset_applications,
                work.offset_additions,
            ] {
                write!(runs, "\t{count}")?;
            }
            write!(
                runs,
                "\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                err.value,
                err.gap,
                err.probability,
                err.changed,
                err.ties,
                err.reversed,
                err.gain,
                err.loss,
                err.loss_time,
                err.loss_state
            )?;
            write!(runs, "\t{}", err.near)?;
            for x in [
                err.remaining,
                err.root,
                err.regret,
                err.greedy_root,
                err.mode_root,
                span.readout,
                span.plain,
                span.weighted,
                span.signed,
                proof.value_bound,
                proof.execution_bound,
                proof.gap_bound,
            ] {
                write!(runs, "\t{x}")?;
            }
            writeln!(
                runs,
                "\t{}\t{}\t{}\t{}",
                u8::from(proof.proven_probability),
                proof.uncertain,
                u8::from(proof.strict),
                u8::from(proof.policy)
            )?;
        }
    }
    assert!(total > 0);
    baselines.flush()?;
    runs.flush()
}
