//! Test-only access to the request's actual private representation.

use super::{Posterior, Rng, Stop, VisitSampler};
use std::io::{self, BufRead, Write};
use std::str::{FromStr, SplitWhitespace};

fn number<T: FromStr>(fields: &mut SplitWhitespace<'_>) -> T {
    fields
        .next()
        .expect("short row")
        .parse()
        .ok()
        .expect("number")
}

fn column<T: FromStr>(fields: &mut SplitWhitespace<'_>, d: usize) -> Vec<T> {
    (0..d).map(|_| number(fields)).collect()
}

fn check_live() {
    let mut prior: VisitSampler = [0, 1, 9, 0, 3, 19, 2].into_iter().collect();
    let saved = prior.clone();
    let mut rng = Rng::new(305);
    for draws in [1, 2, 3, 4, 5, 13, 41, 1024] {
        for (lo, hi) in [(1, 4), (3, 3), (1, u64::MAX), (u64::MAX - 2, u64::MAX)] {
            for _ in 0..16 {
                let mut reference = rng.clone();
                let request = prior.posterior(draws, lo..=hi, &mut rng).unwrap();
                let control = prior.posterior(draws, lo..=hi, &mut reference).unwrap();
                assert_eq!(request.slots(), control.slots());
                assert_eq!(prior, saved);
                let a: Vec<_> = request
                    .slots()
                    .iter()
                    .map(|&i| if i % 2 == 0 { lo } else { hi })
                    .collect();
                let b: Vec<_> = request
                    .slots()
                    .iter()
                    .map(|&i| if i % 2 == 0 { hi } else { lo })
                    .collect();
                assert!(request.gradient(&a[1..], &b).is_none());
                assert!(request.gradient(&a, &b[1..]).is_none());
                let mut wrong = a.clone();
                wrong.push(lo);
                assert!(request.gradient(&wrong, &b).is_none());
                assert!(request.linear(&wrong, &b).is_none());
                assert!(request.gradient(&b, &wrong).is_none());
                wrong.pop();
                wrong[0] = lo - 1;
                assert!(request.gradient(&wrong, &b).is_none());
                assert!(request.linear(&wrong, &b).is_none());
                if hi < u64::MAX {
                    wrong[0] = hi + 1;
                    assert!(request.gradient(&a, &wrong).is_none());
                }
                if draws == 1 {
                    assert!(request.gradient(&a, &b).is_none());
                    assert!(request.linear(&a, &b).is_none());
                } else {
                    let quick = request.linear(&a, &b).unwrap();
                    assert!(quick.iter().sum::<f64>().abs() < 1e-12);
                    assert_eq!(request.linear(&a, &a).unwrap(), vec![0.0; a.len()]);
                    let forward = request.gradient(&a, &b).unwrap();
                    let backward = request.gradient(&b, &a).unwrap();
                    assert_eq!(request.gradient(&a, &a).unwrap(), vec![0.0; a.len()]);
                    assert!(forward.iter().sum::<f64>().abs() < 1e-12);
                    for (u, v) in forward.into_iter().zip(backward) {
                        assert!((u + v).abs() < 1e-12);
                    }
                }
                assert_eq!(
                    request.finish(&b, &mut rng),
                    control.finish(&b, &mut reference)
                );
                assert_eq!(rng, reference);
            }
        }
    }
}

impl Posterior {
    pub fn check_study() {
        check_live();
        let linear = std::env::args().nth(1).as_deref() == Some("linear");
        let mut out = io::BufWriter::new(io::stdout().lock());
        let (mut rows, mut coordinates, mut small) = (0, 0, 0);
        let (mut max, mut mass, mut relative) = (0.0_f64, 0.0_f64, 0.0_f64);
        for line in io::stdin().lock().lines() {
            let line = line.unwrap();
            let mut fields = line.split_whitespace();
            let k = number(&mut fields);
            let d = number(&mut fields);
            let total: u128 = number(&mut fields);
            let lo = number(&mut fields);
            let hi: u64 = number(&mut fields);
            let initial = number(&mut fields);
            let slots = column(&mut fields, d);
            let terminals = column(&mut fields, k);
            let stops = terminals
                .into_iter()
                .map(|terminal| Stop {
                    terminal,
                    end: number(&mut fields),
                })
                .collect();
            let counts = column(&mut fields, d);
            let student = column(&mut fields, d);
            let teacher = column(&mut fields, d);
            let reference = column::<f64>(&mut fields, d);
            assert!(fields.next().is_none());
            let plan = Self {
                slots,
                counts,
                initial,
                stops,
                lo,
                hi,
                upper: total * u128::from(hi),
            };
            let actual = if linear {
                plan.linear(&student, &teacher)
            } else {
                plan.gradient(&student, &teacher)
            }
            .unwrap();
            let agrees = (0..d).all(|i| {
                u128::from(student[i]) * u128::from(teacher[0])
                    == u128::from(student[0]) * u128::from(teacher[i])
            });
            if agrees {
                assert!(actual.iter().all(|&v| v == 0.0));
            }
            assert_eq!(actual.len(), d);
            let drift = actual.iter().sum::<f64>().abs();
            assert!(drift <= 1e-12, "mass {drift} on {line}");
            mass = mass.max(drift);
            for (value, expected) in actual.into_iter().zip(reference) {
                let difference = (value - expected).abs();
                assert!(difference <= 1e-12, "observed {value} on {line}");
                max = max.max(difference);
                if d == 2 && lo == u64::MAX - 2 && expected != 0.0 {
                    let ratio = difference / expected.abs();
                    assert!(ratio < 1e-10, "tiny {value} on {line}");
                    relative = relative.max(ratio);
                    small += 1;
                }
                coordinates += 1;
                out.write_all(&value.to_le_bytes()).unwrap();
            }
            rows += 1;
        }
        out.flush().unwrap();
        eprintln!(
            "rows {rows} coordinates {coordinates} max {max:e} mass {mass:e} near {small} relative {relative:e}"
        );
        assert!(rows > 0 && small > 0);
    }
}
