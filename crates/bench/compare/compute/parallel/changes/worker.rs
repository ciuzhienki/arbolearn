//! Measure a complete stream on one solver. Every report uses little-endian fields.
pub mod inputs;
pub mod oracle;
pub mod score;
pub mod service;

use inputs::{Pattern, Stream, generate};
use score::{Answer, Best, Three};
use service::{Method, Service, Snapshot, Work};
use std::{fs::File, hint::black_box, io::Write, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

trait Wire: Answer {
    fn serialize(&self, bytes: &mut Vec<u8>);
}

impl Wire for Best {
    fn serialize(&self, bytes: &mut Vec<u8>) {
        bytes.extend(self.0.to_le_bytes());
    }
}

impl Wire for Three {
    fn serialize(&self, bytes: &mut Vec<u8>) {
        for short in [self.best, self.prior_loss, self.prior_mass, self.prior_mode] {
            bytes.extend(short.to_le_bytes());
        }
        for long in [self.forward_loss, self.forward_mass, self.forward_mode] {
            bytes.extend(long.to_le_bytes());
        }
    }
}

fn publish<A: Wire>(buf: &mut Vec<u8>, stream: &Stream, out: &[A]) {
    buf.extend_from_slice(&stream.input);
    for row in out {
        row.serialize(buf);
    }
}

fn calibration() -> u128 {
    let mut samples = [0; 1001];
    for x in &mut samples {
        let t = Instant::now();
        black_box(());
        let _ = black_box(t.elapsed());
        *x = t.elapsed().as_nanos();
    }
    samples.sort_unstable();
    samples[500]
}

struct Input {
    seed: u64,
    n: usize,
    width: usize,
    pattern: Pattern,
}

fn run<A: Wire, const MATCH: bool>(
    input: Input,
    method: Option<Method>,
    direct: impl Fn(&[u8], &[u8], &[u8], usize) -> Vec<A>,
) -> Result<()> {
    let Input {
        n,
        width,
        seed,
        pattern,
    } = input;
    let overhead = calibration();
    let t = Instant::now();
    let (d, p, mut stream) = generate(seed, n, width);
    let start = t.elapsed().as_nanos();
    let t = Instant::now();
    let initial = Snapshot::new(width, black_box(&stream.input))?;
    let validate = t.elapsed().as_nanos();
    let t = Instant::now();
    let (mut service, mut answers) = if let Some(role) = method {
        let mut out = vec![A::default(); n];
        let solver = Service::<A, MATCH>::new(&d, &p, initial, role, &mut out)?;
        (Some(solver), out)
    } else {
        (None, direct(&d, &p, &stream.input, width))
    };
    black_box(&answers);
    let prepare = t.elapsed().as_nanos();
    let size = service.as_ref().map_or(0, Service::storage);
    let reply = size_of_val(&answers[..]);
    let t = Instant::now();
    let mut bytes = Vec::with_capacity(13 * n * width + 11 * reply);
    bytes.extend_from_slice(&d);
    bytes.extend_from_slice(&p);
    publish(&mut bytes, &stream, &answers);
    let encode = t.elapsed().as_nanos();
    println!("setup\t{overhead}\t{start}\t{validate}\t{prepare}\t{size}\t{reply}\t{encode}");

    for i in 0..10 {
        let t = Instant::now();
        stream.advance(pattern);
        let produce = t.elapsed().as_nanos();
        let t = Instant::now();
        let snap = Snapshot::new(width, black_box(&stream.input))?;
        let validated = black_box(snap);
        let check = t.elapsed().as_nanos();
        let t = Instant::now();
        let work = if let Some(solver) = &mut service {
            solver.run(validated, black_box(&mut answers))?
        } else {
            answers = direct(&d, &p, &stream.input, width);
            Work::default()
        };
        black_box((&work, &answers));
        let solve = t.elapsed().as_nanos();
        let t = Instant::now();
        publish(&mut bytes, &stream, &answers);
        let write = t.elapsed().as_nanos();
        let Work {
            reused,
            patched,
            restarted,
            full,
        } = work;
        println!(
            "call\t{i}\t{produce}\t{check}\t{solve}\t{write}\t{reused}\t{patched}\t{restarted}\t{full}"
        );
    }
    let t = Instant::now();
    File::create_new("stream.bin")?.write_all(&bytes)?;
    let elapsed = t.elapsed().as_nanos();
    println!("file\t{}\t{elapsed}", bytes.len());
    Ok(())
}

fn dispatch<const MATCH: bool>(input: Input, contract: &str, name: &str) -> Result<()> {
    let method = match name {
        "oracle" if contract == "three" => None,
        "scan" => Some(Method::Scan),
        "blocks" => Some(Method::Blocks),
        "rows" => Some(Method::Rows),
        "changes" => Some(Method::Changes),
        _ => return Err("unknown method".into()),
    };
    match contract {
        "three" => run::<Three, MATCH>(input, method, oracle::solve::<MATCH>),
        "max" => run::<Best, MATCH>(input, method, |_, _, _, _| unreachable!()),
        _ => Err("unknown contract".into()),
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [key, n, w, task, feed, contract, method] = args.as_slice() else {
        return Err("hex-key orders width task feed contract method".into());
    };
    let pattern = match feed.as_str() {
        "single" => Pattern::Single,
        "dense" => Pattern::Dense,
        "same" => Pattern::Same,
        "cluster" => Pattern::Cluster,
        "several" => Pattern::Several,
        _ => return Err("unknown feed".into()),
    };
    let input = Input {
        n: n.parse()?,
        width: w.parse()?,
        seed: u64::from_str_radix(key, 16)?,
        pattern,
    };
    match task.as_str() {
        "match" => dispatch::<true>(input, contract, method),
        "bottleneck" => dispatch::<false>(input, contract, method),
        _ => Err("unknown task".into()),
    }
}
