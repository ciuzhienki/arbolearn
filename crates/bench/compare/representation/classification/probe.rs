use arbolearn::learning::linear::{Error, Linear};
use std::{array::from_fn, hint::black_box, io::Read, str::SplitWhitespace, time::Instant};

fn number<T: std::str::FromStr>(args: &mut SplitWhitespace<'_>) -> T
where
    T::Err: std::fmt::Debug,
{
    args.next().unwrap().parse().unwrap()
}

#[inline(never)]
fn fit<const D: usize, const K: usize>(
    x: &[([f64; D], [f64; K])],
    lam: f64,
) -> Result<Linear<D, K>, Error> {
    Linear::fit_softmax(x.iter().copied(), lam)
}

#[inline(never)]
fn weights(id: usize, w: impl Iterator<Item = f64>) {
    print!("{id} Ok");
    for v in w {
        print!(" {v}");
    }
    println!();
}

fn run<const D: usize, const K: usize>(
    id: usize,
    n: usize,
    lam: f64,
    words: &mut SplitWhitespace<'_>,
    reps: usize,
) {
    let x: Vec<([f64; D], [f64; K])> = (0..n)
        .map(|_| (from_fn(|_| number(words)), from_fn(|_| number(words))))
        .collect();
    let model = fit(&x, lam);
    if reps == 0 {
        match model {
            Ok(m) => weights(id, m.weights().iter().flatten().copied()),
            Err(e) => println!("{id} {e:?}"),
        }
    } else {
        let expected = usize::from(model.is_ok()) * reps;
        let mut ok = 0;
        let start = Instant::now();
        for _ in 0..reps {
            ok += usize::from(black_box(fit(black_box(&x), black_box(lam))).is_ok());
        }
        let ns = start.elapsed().as_nanos();
        assert_eq!(ok, expected);
        println!("{id},{ok},{reps},{ns}");
    }
}

fn main() {
    // A timing window requires an explicit nonzero repetition count.
    let reps: usize = std::env::args().nth(1).map_or(0, |s| s.parse().unwrap());
    let mut source = String::new();
    std::io::stdin().read_to_string(&mut source).unwrap();
    let mut words = source.split_whitespace();
    while let Some(value) = words.next() {
        let id = value.parse::<usize>().unwrap();
        let n: usize = number(&mut words);
        let d: usize = number(&mut words);
        let k: usize = number(&mut words);
        let lam: f64 = number(&mut words);
        include!("dispatch.rs");
    }
}
