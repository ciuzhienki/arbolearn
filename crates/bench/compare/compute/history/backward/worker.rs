//! One independent fit per budget and method. Inputs contain no task identifiers or evaluation laws.

use arbolearn::learning::linear::Linear;
use std::{
    array::from_fn,
    io::{self, Read, Write},
    time::Instant,
};

const CONTEXTS: usize = 12;
const STATES: usize = 48;
const METHODS: usize = 7;
type Values = [[f64; 5]; CONTEXTS];
type Scores = [[[f64; STATES]; 2]; 4];

fn features(c: usize, s: usize) -> [f64; 8] {
    let x = (c / 4) as f64 - 1.;
    let y = (2. * (c % 4) as f64 - 3.) / 3.;
    let s = (2. * s as f64 - 3.) / 3.;
    [1., x, y, s, x * y, x * s, y * s, s * s]
}

fn nearest(mask: u16, c: usize, k: usize) -> u16 {
    if mask & (1 << c) != 0 {
        return 1 << c;
    }
    let distances: [usize; CONTEXTS] = from_fn(|j| {
        if mask & (1 << j) == 0 {
            return usize::MAX;
        }
        9 * (c / 4).abs_diff(j / 4).pow(2) + 4 * (c % 4).abs_diff(j % 4).pow(2)
    });
    let mut sorted = distances;
    sorted.sort_unstable();
    let cutoff = sorted[k - 1];
    assert_ne!(cutoff, usize::MAX);
    distances
        .iter()
        .enumerate()
        .fold(0, |m, (j, &d)| m | (u16::from(d <= cutoff) << j))
}

fn structured([reward, a, b, c, d, end]: [f64; 6], next: [f64; 5]) -> f64 {
    let mass = [a, b, c, d, end].map(|v| v.max(0.));
    let denominator: f64 = mass.iter().sum();
    let future = if denominator == 0. {
        0.
    } else {
        mass.iter().zip(next).map(|(p, v)| p * v).sum::<f64>() / denominator
    };
    reward.clamp(0., 1.) + future
}

#[derive(Clone, Copy, Default)]
struct Cell {
    reward: u32,
    counts: [u32; 5],
}

fn plan(cells: &[Cell; STATES], set: u16, s: usize, next: [f64; 5]) -> f64 {
    let mut n = 0;
    let mut total = 0.;
    let mut set = set;
    while set != 0 {
        let j = set.trailing_zeros() as usize;
        set &= set - 1;
        let Cell { reward, counts } = cells[4 * j + s];
        total += f64::from(reward) / 8.;
        for (count, value) in counts.into_iter().zip(next) {
            n += count;
            total += f64::from(count) * value;
        }
    }
    total / f64::from(n)
}

// Each group holds four sampled (reward in eighths, successor or terminal) pairs.
struct Data<'a> {
    mask: u16,
    contexts: Vec<usize>,
    bytes: &'a [u8],
}

impl Data<'_> {
    fn rows(
        &self,
        block: usize,
        budget: usize,
    ) -> impl ExactSizeIterator<Item = (usize, usize, u8, usize)> {
        let states = 4 * self.contexts.len();
        (0..states * budget).map(move |i| {
            let j = i / budget;
            let start = (block * states + j) * 8 + 2 * (i % budget);
            (
                self.contexts[j / 4],
                j % 4,
                self.bytes[start],
                self.bytes[start + 1] as usize,
            )
        })
    }
}

fn actions(q: &Scores) -> [u8; 4 * STATES] {
    from_fn(|i| {
        let [a, b] = &q[i / STATES];
        u8::from(b[i % STATES] - a[i % STATES] > 1e-10)
    })
}

fn fit(data: &Data, budget: usize, method: usize) -> (Scores, [u8; 4 * STATES], [u64; 3]) {
    let setup = Instant::now();
    let sets: [u16; CONTEXTS] = from_fn(|c| match method {
        1 | 5 => nearest(data.mask, c, 1),
        2 => nearest(data.mask, c, 2),
        3 => nearest(data.mask, c, 4),
        _ => data.mask,
    });
    let mut q = [[[0.; STATES]; 2]; 4];
    let mut next: Values = [[0.; 5]; CONTEXTS];
    let mut prepare = setup.elapsed();
    let mut score = std::time::Duration::ZERO;
    for (h, stage) in q.iter_mut().enumerate().rev() {
        for (a, output) in stage.iter_mut().enumerate() {
            let t = Instant::now();
            let rows = data.rows(2 * (3 - h) + a, budget);
            let mut emit = |predict: &dyn Fn(usize, usize) -> f64| {
                prepare += t.elapsed();
                let start = Instant::now();
                for (i, y) in output.iter_mut().enumerate() {
                    let raw = predict(i / 4, i % 4);
                    assert!(raw.is_finite());
                    *y = raw.clamp(0., 1.);
                }
                score += start.elapsed();
            };
            match method {
                0 => {
                    let labels =
                        rows.map(|(c, s, r, j)| (features(c, s), [f64::from(r) / 8. + next[c][j]]));
                    let model = Linear::fit(labels, 1.).unwrap();
                    emit(&|c, s| model.predict(features(c, s))[0]);
                }
                6 => {
                    let labels = rows.map(|(c, s, r, j)| {
                        let mut y = [0.; 6];
                        y[0] = f64::from(r) / 8.;
                        y[1 + j] = 1.;
                        (features(c, s), y)
                    });
                    let model = Linear::fit(labels, 1.).unwrap();
                    emit(&|c, s| structured(model.predict(features(c, s)), next[c]));
                }
                1..=5 => {
                    let mut cells = [Cell::default(); STATES];
                    for (c, s, r, j) in rows {
                        let row = &mut cells[4 * c + s];
                        row.reward += u32::from(r);
                        row.counts[j] += 1;
                    }
                    emit(&|c, s| {
                        let local = plan(&cells, sets[c], s, next[c]);
                        if method == 5 {
                            (local + plan(&cells, data.mask, s, next[c])) * 0.5
                        } else {
                            local
                        }
                    });
                }
                _ => unreachable!(),
            }
        }
        let t = Instant::now();
        for (c, row) in next.iter_mut().enumerate() {
            for (s, v) in row[..4].iter_mut().enumerate() {
                let i = 4 * c + s;
                *v = stage[0][i].max(stage[1][i]);
            }
        }
        score += t.elapsed();
    }
    let t = Instant::now();
    let policy = actions(&q);
    let times = [prepare, score, t.elapsed()].map(|d| d.as_nanos() as u64);
    (q, policy, times)
}

fn main() -> io::Result<()> {
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input)?;
    let mut bytes = &input[..];
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut index = 0;
    while !bytes.is_empty() {
        let (header, bytes_left) = bytes
            .split_at_checked(2)
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        let mask = u16::from_le_bytes(header.try_into().unwrap());
        assert!(mask < (1 << CONTEXTS) && matches!(mask.count_ones(), 6 | 8));
        let contexts: Vec<_> = (0..CONTEXTS).filter(|j| mask & (1 << j) != 0).collect();
        let (raw, tail) = bytes_left
            .split_at_checked(256 * contexts.len())
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        let data = Data {
            mask,
            contexts,
            bytes: raw,
        };
        for row in raw.as_chunks::<2>().0 {
            assert!(row[0] <= 8 && row[1] <= 4);
        }
        assert!(
            raw[..raw.len() / 4]
                .as_chunks::<2>()
                .0
                .iter()
                .all(|row| row[1] == 4)
        );
        for budget in [1, 4] {
            for offset in 0..METHODS {
                let method = (index + offset) % METHODS;
                let (q, policy, times) = fit(&data, budget, method);
                out.write_all(&[method as u8])?;
                for value in q.into_iter().flatten().flatten() {
                    out.write_all(&value.to_le_bytes())?;
                }
                out.write_all(&policy)?;
                for t in times {
                    out.write_all(&t.to_le_bytes())?;
                }
            }
            index += 1;
        }
        bytes = tail;
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cutoff_includes_ties_and_prefers_exact_matches() {
        let mask = 0xfff ^ ((1 << 2) | (1 << 4) | (1 << 7) | (1 << 9));
        assert_eq!(nearest(mask, 2, 1), (1 << 1) | (1 << 3));
        assert_eq!(nearest(mask, 4, 2), (1 << 0) | (1 << 5) | (1 << 8));
        assert_eq!(nearest(mask, 0, 4), 1);
    }

    #[test]
    fn normalization_and_decisions() {
        let next = [1., 1., 0., 0., 0.];
        assert_eq!(structured([0., 1., -1., 0., 0., 3.], next), 0.25);
        assert_eq!(structured([1.1, -1., 0., 0., 0., 0.], next), 1.);
        let mut q = [[[0.; STATES]; 2]; 4];
        q[0][1][0] = 1e-10;
        q[3][1][47] = 1.01e-10;
        assert_eq!(actions(&q)[0], 0);
        assert_eq!(actions(&q)[191], 1);
    }

    #[test]
    fn terminal_excludes_continuation_and_prefix_reads_one_pair() {
        let contexts: Vec<_> = (0..8).collect();
        let mut raw = vec![0; 256 * contexts.len()];
        for row in raw.as_chunks_mut::<8>().0 {
            row.copy_from_slice(&[2, 4, 1, 4, 1, 4, 1, 4]);
        }
        let data = Data {
            mask: 255,
            contexts,
            bytes: &raw,
        };
        for method in [0, 6] {
            let (q, policy, _) = fit(&data, 1, method);
            assert_eq!(policy, [0; 192]);
            for stage in q {
                assert_eq!(stage[0], stage[1]);
                for v in stage[0] {
                    assert!((0.20..0.26).contains(&v));
                }
            }
        }
        for method in 1..=5 {
            let (q, _, _) = fit(&data, 1, method);
            assert!(q.into_iter().flatten().flatten().all(|x| x == 0.25));
            let (q, _, _) = fit(&data, 4, method);
            assert!(q.into_iter().flatten().flatten().all(|x| x == 0.15625));
        }
    }
}
