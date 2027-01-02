//! This module only exists in the disposable measurement build.

use super::*;
use arbolearn::rng::Rng;
use std::io::{self, BufRead};

mod measure;
mod work;

struct Case {
    id: String,
    lanes: usize,
    steps: usize,
    planes: usize,
    g: f64,
    l: f64,
    first: usize,
    host: TraceBatch,
    state: Option<Vec<f64>>,
}

impl Case {
    fn create(fields: &[&str]) -> Result<Self, Error> {
        let [id, seed, b, t, planes, signal, gamma, lambda, _, first] = fields else {
            return Err(Error::Config);
        };
        let lanes = b.parse::<usize>().unwrap();
        let steps = t.parse::<usize>().unwrap();
        let planes = planes.parse::<usize>().unwrap();
        let mut rng = Rng::new(seed.parse().unwrap());
        let n = steps * lanes;
        let m = n - lanes;
        let mut r = vec![0.; n];
        let mut v = vec![0.; n];
        let mut q = vec![0.; m];
        let mut d = vec![1.; n];
        let length = steps / 3;
        let shared = steps / 4 + (rng.open01() * (steps / 8) as f64) as usize;
        for lane in 0..lanes {
            let start = if *signal == "shift" {
                (rng.open01() * (steps - length - 1) as f64) as usize
            } else {
                shared
            };
            for j in 0..steps {
                let i = j * lanes + lane;
                let active = match *signal {
                    "dense" => true,
                    "flat" => false,
                    "island" | "shift" => !(start..start + length).contains(&j),
                    "sparse" => rng.open01() < 1. / 512.,
                    "tail" => j == steps - 1,
                    "zero" => {
                        assert_eq!(planes, 2);
                        r[i] = if j == steps - 1 {
                            -f64::from_bits(1)
                        } else {
                            -0.
                        };
                        false
                    }
                    _ => return Err(Error::Config),
                };
                if active {
                    r[i] = 2. * rng.open01() - 1.;
                    if planes != 2 {
                        v[i] = 2. * rng.open01() - 1.;
                        if i < m {
                            q[i] = 2. * rng.open01() - 1.;
                        }
                    }
                }
            }
        }
        // Preserve the full layout even on a zero or terminal-only trace.
        if planes == 5 {
            q[0] = 0.5;
        }
        let host = if planes == 2 {
            TraceBatch::from_edge_columns(lanes, &r, &d, |x| *x)?
        } else {
            let next = if planes == 5 { &q } else { &v[..m] };
            TraceBatch::from_columns(lanes, &r, &d, &v, next, &vec![1.; m], None)?
        };
        let state = if planes == 3 {
            // Same state-value trace as the shared host layout. A negative
            // final discount retains its bootstrap but closes the trace.
            d[m..].fill(-1.);
            Some([r, d, v].concat())
        } else {
            None
        };
        Ok(Self {
            id: id.to_string(),
            lanes,
            steps,
            planes,
            g: gamma.parse().unwrap(),
            l: lambda.parse().unwrap(),
            first: first.parse().unwrap(),
            host,
            state,
        })
    }

    fn upload(&self) -> CudaTraceBatch {
        if let Some(state) = &self.state {
            CudaTraceBatch::upload(0, self.lanes, self.lanes * self.steps, state.clone())
        } else {
            self.host.cuda(0)
        }
    }

    fn layout<const P: bool>(&self) -> (usize, usize) {
        let h = prediction_tile::<P>(self.steps, self.lanes, self.g * self.l).unwrap();
        let w = if P {
            h
        } else {
            let enough = (self.steps * self.lanes).div_ceil(2048).next_power_of_two();
            enough.max(64).max(h / 4).min(h)
        };
        (w, h)
    }
}

pub fn run() -> Result<(), Error> {
    let rounds = std::env::args().nth(1).unwrap().parse().unwrap();
    let mut requests = 0;
    for line in io::stdin().lock().lines() {
        requests += 1;
        assert!(rounds > 0 || requests == 1, "one cold request per process");
        let line = line.unwrap();
        let fields: Vec<_> = line.split('\t').collect();
        let case = Case::create(&fields)?;
        assert!(case.first < 2 && case.g > 0. && case.l > 0.);
        match fields[8] {
            "0" => measure::compare::<false>(&case, rounds)?,
            "1" => measure::compare::<true>(&case, rounds)?,
            _ => return Err(Error::Config),
        }
    }
    assert!(requests > 0);
    Ok(())
}
