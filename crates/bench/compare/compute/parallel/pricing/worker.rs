//! Collect one ten-request trajectory. The consumer needs an empty private directory.
pub mod market;
pub mod oracle;
pub mod reduce;
pub mod service;
pub mod stream;

use market::Feed;
use reduce::{Decision, Maximum, Separate, Summary, Together};
use service::{Service, Strategy, Work};
use std::{fs::File, hint::black_box, io::Write, time::Instant};
use stream::{Pattern, Stream};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

trait Reply: Copy + Default {
    const COUNT: usize;
    fn get(self, rule: usize) -> Decision;
}

impl Reply for Decision {
    const COUNT: usize = 1;
    fn get(self, _: usize) -> Decision {
        self
    }
}

impl Reply for [Decision; 3] {
    const COUNT: usize = 3;
    fn get(self, rule: usize) -> Decision {
        self[rule]
    }
}

fn publish<T: Reply>(raw: &mut Vec<u8>, rows: &[T]) {
    for rule in 0..T::COUNT {
        for d in rows {
            let d = d.get(rule);
            raw.extend(d.numerator.to_le_bytes());
            raw.extend(d.denominator.to_le_bytes());
            raw.extend(d.best.to_le_bytes());
            raw.extend(d.mode.to_le_bytes());
        }
    }
}

fn message(raw: &mut Vec<u8>, feed: Feed<'_>) {
    match feed {
        Feed::Dense(prices) => raw.extend_from_slice(prices),
        Feed::Changes(items) => {
            for code in items {
                raw.extend(code.to_le_bytes());
            }
        }
        Feed::Unchanged => {}
    }
}

fn timer() -> u128 {
    let mut checks = [0_u128; 1001];
    for sample in &mut checks {
        let t = Instant::now();
        black_box(());
        let _ = black_box(t.elapsed());
        *sample = t.elapsed().as_nanos();
    }
    checks.sort_unstable();
    checks[500]
}

struct Case {
    n: usize,
    stream: Stream,
    pattern: Pattern,
    record: Vec<u8>,
    generation: u128,
    overhead: u128,
}

impl Case {
    fn new(pattern: Pattern, key: u64, n: usize, w: usize) -> Self {
        let overhead = timer();
        let t = Instant::now();
        let stream = Stream::prepared(key, n, w, pattern);
        let generation = t.elapsed().as_nanos();
        let mut record = Vec::with_capacity(16 + 4 * n * w + 11 * 60 * n + 10 * n * w.max(4));
        for h in stream.network.hubs() {
            record.push(h.base);
            record.push(u8::from(h.express));
        }
        for lane in stream.network.lanes() {
            record.extend(lane.hubs);
            record.push(lane.prior);
        }
        record.extend(stream.prices());
        Self {
            n,
            stream,
            pattern,
            record,
            generation,
            overhead,
        }
    }

    fn initial<T: Reply>(&mut self, out: &[T], prep: u128, state: usize) {
        let t = Instant::now();
        publish(&mut self.record, out);
        let bytes = size_of_val(out);
        println!(
            "setup\t{}\t{}\t{prep}\t{state}\t{bytes}\t{}",
            self.overhead,
            self.generation,
            t.elapsed().as_nanos()
        );
    }

    fn reference(&mut self) {
        let t = Instant::now();
        let mut out = oracle::solve(&self.stream.network, self.stream.prices());
        self.initial(&out, t.elapsed().as_nanos(), 0);
        for i in 0..10 {
            let t = Instant::now();
            let feed = self.stream.advance(self.pattern);
            let gen_ns = t.elapsed().as_nanos();
            let t = Instant::now();
            message(&mut self.record, feed);
            let incoming = feed.bytes();
            let writing = t.elapsed().as_nanos();
            let t = Instant::now();
            out = oracle::solve(&self.stream.network, self.stream.prices());
            let solve = t.elapsed().as_nanos();
            let t = Instant::now();
            publish(&mut self.record, &out);
            let writing = writing + t.elapsed().as_nanos();
            println!("call\t{i}\t{gen_ns}\t{solve}\t0\t{writing}\t{incoming}\t0\t0\t0\t0\t0\t0");
        }
    }

    fn run<S: Summary>(&mut self, strategy: Strategy) -> Result<()>
    where
        S::Reply: Reply,
    {
        let t = Instant::now();
        let mut engine = Service::<S>::new(&self.stream.network, self.stream.prices(), strategy)?;
        let mut out = vec![S::Reply::default(); self.n];
        engine.request(Feed::Unchanged, &mut out)?;
        self.initial(&out, t.elapsed().as_nanos(), engine.storage_bytes());
        for i in 0..10 {
            let t = Instant::now();
            let incoming = self.stream.advance(self.pattern);
            let gen_ns = t.elapsed().as_nanos();
            let mut validation = 0;
            let t = Instant::now();
            let work = engine.request_checked(black_box(incoming), black_box(&mut out), || {
                validation = t.elapsed().as_nanos();
            })?;
            black_box((&out, work));
            let service = t.elapsed().as_nanos();
            let t = Instant::now();
            message(&mut self.record, incoming);
            publish(&mut self.record, &out);
            let written = t.elapsed().as_nanos();
            let Work {
                incoming,
                compared_rows,
                rebuilt_rows,
                patched_rows,
                fallback_rows,
                evaluated_slots,
                parent_merges,
            } = work;
            println!(
                "call\t{i}\t{gen_ns}\t{service}\t{validation}\t{written}\t{incoming}\t{compared_rows}\t{rebuilt_rows}\t{patched_rows}\t{fallback_rows}\t{evaluated_slots}\t{parent_merges}"
            );
        }
        Ok(())
    }

    fn run_case(mut self, method: &str) -> Result<()> {
        match method {
            "oracle" => self.reference(),
            "separate" => self.run::<Separate>(Strategy::Scan)?,
            "joint" => self.run::<Together>(Strategy::Scan)?,
            "skip3" => self.run::<Separate>(Strategy::Compare)?,
            "skip" => self.run::<Together>(Strategy::Compare)?,
            "tree" => self.run::<Together>(Strategy::Tournament)?,
            "max" => self.run::<Maximum>(Strategy::Scan)?,
            "skipmax" => self.run::<Maximum>(Strategy::Compare)?,
            "maxtree" => self.run::<Maximum>(Strategy::Tournament)?,
            "update" => self.run::<Together>(Strategy::Update)?,
            "maxupdate" => self.run::<Maximum>(Strategy::Update)?,
            _ => return Err("invalid service".into()),
        }
        let t = Instant::now();
        File::create_new("output.bin")?.write_all(&self.record)?;
        println!("save\t{}\t{}", self.record.len(), t.elapsed().as_nanos());
        Ok(())
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [method, group, seed, n, w] = args.as_slice() else {
        return Err("method feed hex-key orders width".into());
    };
    let pattern = match group.as_str() {
        "refresh" => Pattern::Refresh,
        "hidden" => Pattern::Hidden,
        "spread" => Pattern::Spread,
        "cluster" => Pattern::Cluster,
        "repeat" => Pattern::Repeat,
        "hold" => Pattern::Hold,
        "raise" => Pattern::Raise,
        _ => return Err("invalid feed".into()),
    };
    Case::new(
        pattern,
        u64::from_str_radix(seed, 16)?,
        n.parse()?,
        w.parse()?,
    )
    .run_case(method)
}
