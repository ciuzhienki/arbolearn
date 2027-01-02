//! Compile with --test for batch invariants or as a driver for check.py.
mod serial;

use serial::{
    Arithmetic, Chain, Decision, Row,
    four::{Batch, Work},
};

type Pairs = Vec<[Row; 2]>;
type Output = Vec<[Decision; 2]>;

fn sample(count: usize, h: usize) -> (Pairs, Vec<[f64; 2]>) {
    let rows = (0..count * h)
        .map(|j| {
            std::array::from_fn(|s| {
                let v = j % h * 11 + s * 5 + j / h * 233;
                Row {
                    p: (1 + (v * 17 + 19) % 255) as f64 / 256.,
                    penalty: 2.0_f64.powi(((v * 5 + 31) % 14) as i32 - 12),
                    reward: [
                        ((v * 3 + 5) % 67) as f64 / 128. - 0.25,
                        ((v * 7 + 13) % 41) as f64 / 64. - 0.4,
                    ],
                    next: [
                        ((v * 11 + 3) % 43) as f64 / 42.,
                        ((v * 31 + 37) % 47) as f64 / 46.,
                    ],
                }
            })
        })
        .collect();
    let terminal = (0..count)
        .map(|i| [i as f64 / 16., 0.75 - i as f64 / 4.])
        .collect();
    (rows, terminal)
}

fn verify(
    batch: &Batch<'_>,
    rows: &[[Row; 2]],
    term: &[[f64; 2]],
) -> (Work, Vec<Arithmetic>, Output) {
    let h = rows.len() / term.len();
    let mut out = vec![
        [Decision {
            probability: f64::NAN,
            ..Decision::default()
        }; 2];
        rows.len()
    ];
    let mut methods = vec![Arithmetic::Scaled; term.len()];
    let work = batch.solve(term, &mut out, &mut methods).unwrap();
    let mut scalar = vec![[Decision::default(); 2]; h];
    for (i, model) in rows.chunks_exact(h).enumerate() {
        let expected = Chain::new(model)
            .unwrap()
            .solve(term[i], &mut scalar)
            .unwrap();
        assert_eq!(methods[i], expected);
        for (a, b) in out[i * h..(i + 1) * h]
            .iter()
            .flatten()
            .zip(scalar.iter().flatten())
        {
            assert_eq!(a.probability.to_bits(), b.probability.to_bits());
            assert_eq!(a.value.to_bits(), b.value.to_bits());
            assert_eq!(a.gap.to_bits(), b.gap.to_bits());
            assert_eq!(a.greedy, b.greedy);
        }
    }
    (work, methods, out)
}

#[test]
fn multiple_groups_partial_tiles_and_tails() {
    for count in 1..=11 {
        for h in [1, 15, 16, 17, 31, 32, 33, 128, 2048] {
            let (rows, term) = sample(count, h);
            let batch = Batch::new(&rows, h).unwrap();
            assert!(batch.bytes() >= count * h * 128);
            let (work, _, _) = verify(&batch, &rows, &term);
            assert_eq!(
                work,
                Work {
                    groups: count / 4,
                    rebuilt: 0
                }
            );
        }
    }
}

#[test]
fn retry_exactly_one_chain_in_full() {
    const H: usize = 33;
    let tiny = 2.0_f64.powi(-65);
    let zero = Row {
        p: 0.5,
        penalty: 1.,
        reward: [0.; 2],
        next: [0.; 2],
    };
    for lane in 0..4 {
        for t in [1, 16, 32] {
            let (mut rows, term) = sample(5, H);
            let k = lane * H + t;
            rows[k] = [
                zero,
                Row {
                    reward: [0., tiny],
                    ..zero
                },
            ];
            rows[k - 1] = [Row {
                next: [0., 1.],
                ..zero
            }; 2];
            let (work, methods, out) = verify(&Batch::new(&rows, H).unwrap(), &rows, &term);
            let mut expected = [Arithmetic::Prepared; 5];
            expected[lane] = Arithmetic::RepeatedScaled;
            assert_eq!(methods, expected);
            assert_eq!(
                work,
                Work {
                    groups: 1,
                    rebuilt: 0
                }
            );
            assert_eq!((out[k - 1][0].gap, out[k - 1][0].greedy), (tiny / 2., 1));
        }
    }
}

#[test]
fn mixed_rows_and_changing_terminals() {
    let (mut rows, mut term) = sample(9, 17);
    rows[18][1].p = 2.0_f64.powi(-40);
    let batch = Batch::new(&rows, 17).unwrap();
    let (work, methods, before) = verify(&batch, &rows, &term);
    assert_eq!(methods[1], Arithmetic::Scaled);
    assert_eq!(
        work,
        Work {
            groups: 1,
            rebuilt: 0
        }
    );
    let original = term[6];
    term[6] = [2.0_f64.powi(60); 2];
    let (work, methods, _) = verify(&batch, &rows, &term);
    assert_eq!(methods[6], Arithmetic::Scaled);
    assert_eq!(
        work,
        Work {
            groups: 0,
            rebuilt: 3
        }
    );
    term[6] = original;
    assert_eq!(before, verify(&batch, &rows, &term).2);
}

#[test]
fn reject_shapes_and_domains() {
    use serial::Error;
    let (mut rows, mut term) = sample(4, 3);
    for h in [0, 5, 13] {
        assert!(matches!(Batch::new(&rows, h), Err(Error::Shape)));
    }
    assert!(matches!(Batch::new(&[], 1), Err(Error::Shape)));
    let batch = Batch::new(&rows, 3).unwrap();
    let mut dst = [[Decision::default(); 2]; 12];
    let mut modes = [Arithmetic::Prepared; 4];
    assert_eq!(
        batch.solve(&term[..3], &mut dst, &mut modes),
        Err(Error::Shape)
    );
    assert_eq!(
        batch.solve(&term, &mut dst[..11], &mut modes),
        Err(Error::Shape)
    );
    assert_eq!(
        batch.solve(&term, &mut dst, &mut modes[..3]),
        Err(Error::Shape)
    );
    term[3] = [f64::NAN, 1.];
    assert_eq!(batch.solve(&term, &mut dst, &mut modes), Err(Error::Domain));
    term[3] = [f64::MAX, -f64::MAX];
    assert_eq!(batch.solve(&term, &mut dst, &mut modes), Err(Error::Range));
    rows[11][1].next[1] = 1.1;
    assert!(matches!(Batch::new(&rows, 3), Err(Error::Domain)));
}

#[test]
fn fixed_checksum_in_delivery_order() {
    // Each gap is one. The posterior is 3/4, and the base increments by r0+3/4.
    let rows: Pairs = (0..5 * 17)
        .map(|j| {
            std::array::from_fn(|s| {
                let r = (3 * (j / 17) + j % 17) as f64 / 8. + s as f64 / 2.;
                Row {
                    p: 0.5,
                    penalty: 0.75,
                    reward: [r, r + 1.],
                    next: [0.; 2],
                }
            })
        })
        .collect();
    let term: Vec<_> = (0..5).map(|i| [i as f64 / 16.; 2]).collect();
    let (_, _, out) = verify(&Batch::new(&rows, 17).unwrap(), &rows, &term);
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for d in out.iter().flatten() {
        for byte in [d.probability, d.value, d.gap]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .chain([d.greedy])
        {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
    assert_eq!(hash, 0xdd0f_87c8_55c8_b773);
}

#[cfg(not(test))]
fn main() {
    use std::io::{self, Read, Write};
    let mut text = String::new();
    io::stdin().read_to_string(&mut text).unwrap();
    let mut words = text.split_ascii_whitespace();
    let mut dst = io::BufWriter::new(io::stdout().lock());
    let mut lane = 0;
    while let Some(n) = words.next() {
        let h: usize = n.parse().unwrap();
        let (mut rows, mut term) = sample(4, h);
        let mut next = || words.next().unwrap().parse::<f64>().unwrap();
        term[lane] = [next(), next()];
        let part = lane * h..(lane + 1) * h;
        for pair in &mut rows[part.clone()] {
            *pair = std::array::from_fn(|_| Row {
                p: next(),
                penalty: next(),
                reward: [next(), next()],
                next: [next(), next()],
            });
        }
        let (_, methods, out) = verify(&Batch::new(&rows, h).unwrap(), &rows, &term);
        let mut scaled = vec![[Decision::default(); 2]; h];
        Chain::new(&rows[part.clone()])
            .unwrap()
            .solve_scaled(term[lane], &mut scaled)
            .unwrap();
        writeln!(dst, "{:?}", methods[lane]).unwrap();
        for (a, b) in out[part].iter().flatten().zip(scaled.iter().flatten()) {
            for d in [a, b] {
                writeln!(
                    dst,
                    "{:e} {:e} {:e} {}",
                    d.probability, d.value, d.gap, d.greedy
                )
                .unwrap();
            }
        }
        lane = (lane + 1) % 4;
    }
    dst.flush().unwrap();
}
