//! Pack models in request order. Never sample, reorder or deduplicate chains.
#[path = "../../horizons/generator.rs"]
pub mod generator;
#[path = "../../horizons/holdout.rs"]
pub mod holdout;
pub mod layout;
#[path = "../../chains/serial.rs"]
pub mod serial;

use layout::{Packed, save};
use serial::{Decision, Row};
use std::{
    env, fs,
    io::{self, BufRead},
    path::Path,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Request = (u8, u64, u32);

fn require(ok: bool, msg: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(msg.into()) }
}

fn request(line: &str) -> Option<Request> {
    let mut words = line.split_ascii_whitespace();
    let family = words.next()?.parse().ok()?;
    let seed = words.next()?.parse().ok()?;
    let inverse = words.next()?.parse().ok()?;
    (family <= 2 && (1..=1 << 24).contains(&inverse) && words.next().is_none())
        .then_some((family, seed, inverse))
}

// An exact inverse on the receiving side cannot detect a difference already
// rounded by the sender. Test the subtraction against its original operands.
fn diff(a: f64, b: f64) -> Result<f64> {
    let d = a - b;
    let part = d - a;
    require(
        d.is_finite() && (a - (d - part)) + (-b - part) == 0.,
        "inexact packed difference",
    )?;
    Ok(d)
}

fn generate(h: usize, jobs: &[Request]) -> Result<(Packed, Vec<f64>)> {
    let b = jobs.len();
    let mut input = Packed {
        h,
        b,
        rows: vec![0.; 10 * h * b],
        tail: vec![0.; 3 * b],
    };
    let mut initial = Vec::with_capacity(b);
    for (i, &(family, seed, inverse)) in jobs.iter().enumerate() {
        let price = 1. / f64::from(inverse);
        let model = if family == 2 {
            holdout::model
        } else {
            generator::model
        };
        let (rows, [c, y], mass) = model(family, seed, h, price);
        require(
            rows.len() == h && (0.0..=1.0).contains(&mass),
            "invalid model shape or initial mass",
        )?;
        initial.push(mass);
        input.tail[i] = c;
        input.tail[b + i] = diff(y, c)?;
        input.tail[2 * b + i] = price;
        for (t, [left, right]) in rows.into_iter().enumerate() {
            require(
                left.penalty == price && right.penalty == price,
                "varying row penalty",
            )?;
            let [r, u] = left.reward;
            let [s, w] = right.reward;
            let [a, v] = left.next;
            let [d, z] = right.next;
            let fields = [
                r,
                a,
                diff(s, r)?,
                diff(d, a)?,
                diff(u, r)?,
                diff(v, a)?,
                left.p,
                diff(w, s)?,
                diff(z, d)?,
                right.p,
            ];
            for (k, x) in fields.into_iter().enumerate() {
                input.rows[(10 * t + k) * b + i] = x;
            }
        }
    }
    Ok((input, initial))
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [h, dir] = args.as_slice() else {
        return Err("prepare H OUTDIR".into());
    };
    let h = h.parse()?;
    require((1..=2048).contains(&h), "invalid horizon")?;
    let dir = Path::new(dir);
    require(
        fs::symlink_metadata(dir)?.is_dir() && fs::read_dir(dir)?.next().is_none(),
        "expected an existing empty directory",
    )?;
    let mut jobs = Vec::new();
    for (i, line) in io::stdin().lock().lines().enumerate() {
        require(i < 1024, "too many chains")?;
        jobs.push(request(&line?).ok_or_else(|| format!("invalid request at line {}", i + 1))?);
    }
    let b = jobs.len();
    require(b > 0, "empty request")?;
    let start = Instant::now();
    let (input, initial) = generate(h, &jobs)?;
    let built = start.elapsed().as_nanos();
    input.validate()?;
    let checked = start.elapsed().as_nanos();
    save(&dir.join("rows.bin"), &input.rows)?;
    save(&dir.join("tail.bin"), &input.tail)?;
    save(&dir.join("initial.bin"), &initial)?;
    let total = start.elapsed().as_nanos();
    println!("horizon\tbatch\tpairs\tbytes\tgenerate_pack_ns\tvalidate_ns\twrite_ns\ttotal_ns");
    println!(
        "{h}\t{b}\t{}\t{}\t{built}\t{}\t{}\t{total}",
        h * b,
        8 * b * (10 * h + 4),
        checked - built,
        total - checked
    );
    Ok(())
}
