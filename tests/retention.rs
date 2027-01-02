//! Compare the retained distribution before making any training draws.
#![cfg(feature = "rl")]

use arbolearn::{
    rl::{Replay, Reservoir},
    rng::Rng,
};
use std::num::{NonZeroU64, NonZeroUsize};

const OFFERS: usize = 2048;
const TRIALS: usize = 128;

#[derive(Clone, Copy, Debug)]
enum Stream {
    Stationary,
    Early,
    Late,
}

#[derive(Clone, Copy, Default)]
struct Summary {
    positive: f64,
    covered: usize,
    historical_error: f64,
    current_error: f64,
}

impl Summary {
    fn add(&mut self, kept: f64, history: f64, current: f64) {
        self.positive += kept;
        self.covered += usize::from(kept > 0.);
        self.historical_error += (kept - history).powi(2);
        self.current_error += (kept - current).powi(2);
    }
}

#[test]
fn retention_tracks_different_objectives_from_fifo() {
    for width in [31, 127] {
        for stream in [Stream::Stationary, Stream::Early, Stream::Late] {
            let capacity = NonZeroUsize::new(width).unwrap();
            let mut scores = [Summary::default(); 3];
            for seed in 0..TRIALS {
                let mut data = Rng::new(seed as u64);
                let mut draw = data.fork();
                let mut paired = draw.clone();
                let mut fifo = Replay::new(capacity);
                let mut uniform = Reservoir::new(capacity);
                let mut weighted = Reservoir::new(capacity);
                let mut positives = 0;
                for i in 0..OFFERS {
                    let positive = match stream {
                        Stream::Stationary => data.open01() < 0.5,
                        Stream::Early => i < OFFERS / 32,
                        Stream::Late => i >= OFFERS * 3 / 4,
                    };
                    positives += usize::from(positive);
                    let mass = NonZeroU64::new(if positive { 16 } else { 1 }).unwrap();
                    fifo.push(positive);
                    uniform.offer(positive, &mut draw);
                    weighted.offer_weighted(positive, mass, &mut paired);
                }
                assert_eq!(draw, paired);
                let shares = [
                    fifo.iter().filter(|&&x| x).count(),
                    uniform.iter().filter(|&&x| x).count(),
                    weighted.iter().filter(|&&x| x).count(),
                ];
                // Identical arrival draws, with only the positive weights increased.
                assert!(shares[2] >= shares[1]);
                let current = match stream {
                    Stream::Stationary => 0.5,
                    Stream::Early => 0.,
                    Stream::Late => 1.,
                };
                for (score, n) in scores.iter_mut().zip(shares) {
                    score.add(
                        n as f64 / width as f64,
                        positives as f64 / OFFERS as f64,
                        current,
                    );
                }
            }
            let [fifo, uniform, weighted] = scores;
            match stream {
                Stream::Stationary => {
                    for summary in [fifo, uniform] {
                        let se = (0.25 / (width * TRIALS) as f64).sqrt();
                        assert!((summary.positive / TRIALS as f64 - 0.5).abs() < 5. * se);
                    }
                }
                Stream::Early | Stream::Late => {
                    assert!(uniform.historical_error < fifo.historical_error);
                    assert!(uniform.current_error > fifo.current_error);
                }
            }
            assert!(weighted.positive > uniform.positive);
            for (method, score) in ["fifo", "uniform", "weighted"].into_iter().zip(scores) {
                let n = TRIALS as f64;
                println!(
                    "{width} {stream:?} {method} mean={:.5} coverage={}/{TRIALS} historical_rmse={:.5} current_rmse={:.5}",
                    score.positive / n,
                    score.covered,
                    (score.historical_error / n).sqrt(),
                    (score.current_error / n).sqrt()
                );
            }
        }
    }
}

#[test]
#[ignore = "single-thread release comparison of admission costs"]
fn cost_of_retention() {
    use std::{hint::black_box, time::Instant};
    const ROWS: u64 = 1 << 18;
    let measure = |offer: &dyn Fn()| {
        offer();
        let mut samples = [0.; 21];
        for sample in &mut samples {
            let start = Instant::now();
            offer();
            *sample = start.elapsed().as_secs_f64() * 1e9 / ROWS as f64;
        }
        samples.sort_by(f64::total_cmp);
        (samples[10], samples[19])
    };
    for width in [31, 1024, 8191] {
        let capacity = NonZeroUsize::new(width).unwrap();
        let fifo = measure(&|| {
            let mut store = Replay::new(capacity);
            for row in 0..ROWS {
                store.push(row);
            }
            black_box(store);
        });
        let uniform = measure(&|| {
            let mut rng = Rng::new(9);
            let mut store = Reservoir::new(capacity);
            for row in 0..ROWS {
                store.offer(row, &mut rng);
            }
            black_box(store);
        });
        let weighted = measure(&|| {
            let mut rng = Rng::new(9);
            let mut store = Reservoir::new(capacity);
            for row in 0..ROWS {
                let count = NonZeroU64::new(if row.is_multiple_of(16) { 16 } else { 1 }).unwrap();
                store.offer_weighted(row, count, &mut rng);
            }
            black_box(store);
        });
        println!(
            "{width} slots, ns/offer (median, P95), FIFO={fifo:.2?} uniform={uniform:.2?} weighted={weighted:.2?}"
        );
    }
}
