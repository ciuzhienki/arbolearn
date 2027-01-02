//! Read numeric.py records from stdin. Write interleaved gradient coordinates as f64.

mod solver;

use solver::{Conditional, Scores};
use std::io::{self, Read, Write};

fn word(bytes: &mut &[u8]) -> u64 {
    let (word, tail) = bytes.split_first_chunk::<8>().expect("incomplete input");
    *bytes = tail;
    u64::from_le_bytes(*word)
}

fn main() {
    let local = match std::env::args().nth(1).as_deref() {
        None => false,
        Some("local") => true,
        _ => panic!("expected local or no argument"),
    };
    let mut buffer = Vec::new();
    io::stdin().read_to_end(&mut buffer).unwrap();
    let mut bytes = buffer.as_slice();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut n = 0;
    while !bytes.is_empty() {
        let total = u128::from(word(&mut bytes)) | (u128::from(word(&mut bytes)) << 64);
        let lo = word(&mut bytes);
        let hi = word(&mut bytes);
        let d = word(&mut bytes);
        let _case = word(&mut bytes);
        assert!((1..=65536).contains(&d));
        let scores: Vec<_> = (0..d)
            .map(|_| {
                let row = Scores {
                    count: word(&mut bytes),
                    student: word(&mut bytes),
                    teacher: word(&mut bytes),
                };
                let _ = word(&mut bytes);
                let _ = word(&mut bytes);
                row
            })
            .collect();
        let row = Conditional::new(total, lo, hi, &scores).expect("invalid paid record");
        let symmetric = row.complete();
        let ordered = row.separated(local);
        assert_eq!(symmetric.len(), scores.len());
        assert_eq!(ordered.len(), scores.len());
        for (&a, &b) in symmetric.iter().zip(&ordered) {
            output.write_all(&a.to_le_bytes()).unwrap();
            output.write_all(&b.to_le_bytes()).unwrap();
        }
        n += 1;
    }
    output.flush().unwrap();
    eprintln!("{n} records");
}

#[cfg(test)]
mod tests {
    use super::*;
    use arbolearn::{rng::Rng, root::VisitSampler};

    #[test]
    fn refused_and_constant() {
        let a = Scores {
            count: 1,
            student: 4,
            teacher: 4,
        };
        for (sum, lo, hi) in [
            (0, 4, 4),
            (1, 0, 4),
            (1, 4, 3),
            (1, 5, 6),
            (u128::MAX, 2, 5),
            (1, 1, 3),
        ] {
            assert!(Conditional::new(sum, lo, hi, &[a]).is_none());
        }
        assert!(Conditional::new(3, 2, 7, &[]).is_none());
        assert!(Conditional::new(1, 2, 7, &[a, a]).is_none());
        assert!(Conditional::new(2, 4, 4, &[a, a]).is_none());
        for row in [
            Scores { count: 0, ..a },
            Scores { student: 1, ..a },
            Scores { teacher: 8, ..a },
        ] {
            assert!(Conditional::new(3, 2, 7, &[row]).is_none());
        }
        let single = [a];
        let row = Conditional::new(7, 4, 4, &single).unwrap();
        assert_eq!(row.complete(), [0.]);
        assert_eq!(row.separated(true), [0.]);
        let proportional = [
            Scores {
                count: 3,
                student: 6,
                teacher: 3,
            },
            Scores {
                count: 1,
                student: 4,
                teacher: 2,
            },
        ];
        let same = Conditional::new(7, 2, 6, &proportional).unwrap();
        assert_eq!(same.complete(), [0.; 2]);
        assert_eq!(same.separated(true), [0.; 2]);
    }

    #[test]
    fn consume_only_paid_scores_and_leave_the_posterior_available() {
        let mut prior: VisitSampler = [0, 13, 1, 4, 2, 0, 7, 5, 19].into_iter().collect();
        let base = prior.clone();
        for (lo, hi) in [(1, 15), (1, u64::MAX), (u64::MAX - 1, u64::MAX), (7, 7)] {
            for seed in 0..32 {
                let mut rng = Rng::new(seed);
                let mut copy = rng.clone();
                let plan = prior.posterior(1, lo..=hi, &mut rng).unwrap();
                let control = prior.posterior(1, lo..=hi, &mut copy).unwrap();
                let paid: Vec<_> = plan
                    .slots()
                    .iter()
                    .map(|&j| Scores {
                        count: prior.count(j).unwrap(),
                        student: if j % 2 == 1 { hi } else { lo },
                        teacher: if j % 3 == 0 { hi } else { lo },
                    })
                    .collect();
                let row = Conditional::new(prior.total(), lo, hi, &paid).unwrap();
                for g in [row.complete(), row.separated(false), row.separated(true)] {
                    assert_eq!(g.len(), paid.len());
                    assert!(g.iter().all(|x| x.is_finite()));
                    assert!(g.iter().sum::<f64>().abs() < 1e-12);
                }
                assert_eq!(plan.slots(), control.slots());
                assert_eq!(prior, base);
                assert_eq!(copy.state(), rng.state());
                let responses: Vec<_> = paid.iter().map(|r| r.teacher).collect();
                assert_eq!(
                    plan.finish(&responses, &mut rng),
                    control.finish(&responses, &mut copy)
                );
                assert_eq!(copy.state(), rng.state());
            }
        }
    }

    #[test]
    fn a_small_flow_between_two_equal_ratios_survives() {
        let high = u64::MAX;
        let top = Scores {
            count: 1,
            student: high,
            teacher: high,
        };
        let other = Scores {
            student: high - 1,
            ..top
        };
        let paid = [top, other, other];
        let row = Conditional::new(3, high - 1, high, &paid).unwrap();
        // The visible contrast between the second and third labels is zero.
        // A contribution from a repeat of the terminal is still present.
        let reference = -0.5 / (high as f64);
        assert_eq!(row.separated(false)[1], 0.);
        assert!((row.separated(true)[1] / reference - 1.).abs() < 1e-12);
    }

    #[test]
    fn many_distinct_slots_do_not_require_a_pair_matrix() {
        let n = 65536;
        let paid: Vec<_> = (0..n)
            .map(|i| Scores {
                count: 1,
                student: 3,
                teacher: if i % 2 == 0 { 3 } else { 4 },
            })
            .collect();
        let row = Conditional::new(n, 2, 4, &paid).unwrap();
        let g = row.separated(true);
        assert_eq!(g.len(), n as usize);
        assert!(g.iter().all(|x| x.is_finite()));
        assert!(g.iter().sum::<f64>().abs() < 1e-12);
        assert!(g.iter().any(|x| x.abs() > 1e-12));
    }
}
