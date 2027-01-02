//! Pair potential outcomes while exposing only the paid prefix of each command.

use crate::rng::{Rng, index};

pub const BASE: [usize; 10] = [6, 2, 8, 4, 8, 2, 6, 4, 8, 2];
pub const DELAY: usize = 4;
pub const BYTES: usize = 425;
const DRAWS: usize = 102;

#[derive(Clone, Copy, Default)]
pub struct Model {
    pub fall: [f64; 10],
    pub lag: [f64; 10],
}

// The packed input is kept outside the planner. Each row gets 102 two-bit draws.
pub struct Bank {
    law: Model,
    order: [usize; 10],
    outcomes: [u8; 255],
}

impl Bank {
    pub fn write(seed: u64, band: usize, out: &mut Vec<u8>) -> usize {
        let mut rng = Rng::new(seed);
        let mut order: [u8; 10] = std::array::from_fn(|i| i as u8);
        for i in (1..10).rev() {
            order.swap(i, index(&mut rng, i + 1));
        }
        let fall: [f64; 10] = std::array::from_fn(|j| {
            let u = rng.open01();
            if j % 2 == 0 {
                return 0.005 * u;
            }
            match band {
                1 => 0.002 + 0.118 * u,
                2 if j == 5 || j == 9 => 0.08 + 0.22 * u,
                3 if j == 1 || j == 7 => 0.08 + 0.22 * u,
                _ => 0.002 + 0.038 * u,
            }
        });
        let lag: [f64; 10] = std::array::from_fn(|_| {
            if band == 3 {
                0.55 + 0.30 * rng.open01()
            } else {
                0.15 + 0.40 * rng.open01()
            }
        });
        let mut events = [0u8; 255];
        let mut ticks = 0;
        for j in 0..10 {
            for t in 0..DRAWS {
                let i = j * DRAWS + t;
                let delayed = rng.open01() < lag[j];
                let hit = rng.open01() < fall[j];
                let code = u8::from(delayed) + 2 * u8::from(hit);
                events[i / 4] |= code << (2 * (i % 4));
                ticks += BASE[j] + DELAY * usize::from(delayed);
            }
        }
        for x in fall.into_iter().chain(lag) {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out.extend_from_slice(&order);
        out.extend_from_slice(&events);
        ticks
    }

    pub fn read(raw: &[u8]) -> Self {
        assert_eq!(raw.len(), BYTES);
        let mut cells = raw[..160].as_chunks::<8>().0.iter();
        let mut unpack = || std::array::from_fn(|_| f64::from_le_bytes(*cells.next().unwrap()));
        let law = Model {
            fall: unpack(),
            lag: unpack(),
        };
        let order = std::array::from_fn(|j| raw[160 + j] as usize);
        Self {
            law,
            order,
            outcomes: raw[170..].try_into().unwrap(),
        }
    }

    pub fn truth(&self) -> &Model {
        &self.law
    }

    fn reveal(&self, j: usize, n: usize, left: usize) -> (usize, Option<bool>) {
        assert!(n < DRAWS && left > 0);
        let i = j * DRAWS + n;
        let bits = self.outcomes[i / 4] >> (2 * (i % 4));
        let ticks = BASE[j] + DELAY * usize::from(bits & 1 == 1);
        if ticks > left {
            (left, None)
        } else {
            (ticks, Some(bits & 2 == 2))
        }
    }

    pub fn paid(&self, cap: usize, scheme: usize) -> Ledger {
        allocate(cap, scheme, &self.order, |j, n, left| {
            self.reveal(j, n, left)
        })
    }
}

#[derive(Default, Clone, Copy)]
pub struct Samples {
    pub n: usize,
    pub falls: usize,
    pub delays: usize,
    pub ticks: usize,
}

#[derive(Default)]
pub struct Ledger {
    pub rows: [Samples; 10],
    pub paid: usize,
    pub calibration: usize,
    pub express: usize,
    pub tail: usize,
    pub censored: usize,
    pub dropped: usize,
    pub trace: Vec<u8>,
}

fn allocate(
    cap: usize,
    scheme: usize,
    order: &[usize; 10],
    mut reveal: impl FnMut(usize, usize, usize) -> (usize, Option<bool>),
) -> Ledger {
    let mut bill = Ledger::default();
    if cap == 0 {
        return bill;
    }
    assert!(matches!(cap, 200 | 300) && scheme <= 6);
    let mut counts = [0; 10];
    let mut buy = |j: usize, bill: &mut Ledger, accept: bool| {
        let (ticks, event) = reveal(j, counts[j], cap - bill.paid);
        counts[j] += 1;
        bill.paid += ticks;
        bill.trace.push(j as u8);
        if accept {
            let row = &mut bill.rows[j];
            row.n += 1;
            row.ticks += ticks;
            row.falls += usize::from(event.unwrap());
            row.delays += usize::from(ticks > BASE[j]);
        } else {
            bill.tail += ticks;
            bill.dropped += usize::from(event.is_some());
            bill.censored += usize::from(event.is_none());
        }
        ticks
    };
    for j in 0..10 {
        for _ in 0..2 {
            buy(j, &mut bill, true);
        }
    }
    bill.calibration = bill.paid;
    while bill.paid < cap {
        let left = cap - bill.paid;
        let group = match scheme {
            0 => 0,
            4 => 1,
            _ => usize::from(4 * bill.express <= scheme * (bill.paid - bill.calibration)),
        };
        let key = |j: usize| {
            (
                scheme <= 4 && j % 2 != group,
                if scheme == 6 {
                    bill.rows[j].ticks
                } else {
                    bill.rows[j].n
                },
            )
        };
        let candidate = order
            .iter()
            .copied()
            .filter(|&j| BASE[j] + DELAY <= left)
            .min_by_key(|&j| key(j));
        let row = candidate.unwrap_or_else(|| *order.iter().min_by_key(|&&j| BASE[j]).unwrap());
        let ticks = buy(row, &mut bill, candidate.is_some());
        bill.express += (row % 2) * ticks;
    }
    assert_eq!(bill.paid, cap);
    bill
}

#[derive(Clone, Copy, Default)]
pub struct Prior {
    pub n: usize,
    pub events: usize,
    pub doubles: usize,
}

impl Prior {
    fn add(&mut self, pair: [bool; 2]) {
        self.n += 1;
        self.events += pair.into_iter().map(usize::from).sum::<usize>();
        self.doubles += usize::from(pair == [true, true]);
    }
    fn mean(self) -> f64 {
        (self.events as f64 + 0.5) / (2 * self.n + 1) as f64
    }
    fn estimate(self, n: usize, count: usize, k: f64) -> f64 {
        let mean = self.mean();
        if n == 0 || k.is_infinite() {
            return mean;
        }
        (mean * k + count as f64) / (k + n as f64)
    }
}

#[derive(Default)]
pub struct History {
    pub ticks: usize,
    pub fall: [Prior; 10],
    pub lag: [Prior; 10],
}

impl History {
    // The skill slot is public. Keep row means distinct while pooling evidence of heterogeneity.
    pub fn concentration(rows: &[Prior; 10], slot: usize) -> f64 {
        let (mut covariance, mut scale) = (0., 0.);
        for item in rows.iter().skip(slot).step_by(2) {
            assert!(item.n > 0);
            let p = item.mean();
            covariance += item.doubles as f64 / item.n as f64 - p * p;
            scale += p * (1. - p);
        }
        if covariance <= 0. {
            f64::INFINITY
        } else {
            (scale / covariance - 1.).max(0.)
        }
    }
    pub fn read(input: &[u8]) -> Self {
        let mut out = Self::default();
        for data in input.as_chunks::<BYTES>().0 {
            let bank = Bank::read(data);
            for (j, &duration) in BASE.iter().enumerate() {
                let mut hits = [false; 2];
                let mut delays = [false; 2];
                for i in 0..2 {
                    let (ticks, event) = bank.reveal(j, i, duration + DELAY);
                    out.ticks += ticks;
                    hits[i] = event.unwrap();
                    delays[i] = ticks > duration;
                }
                out.fall[j].add(hits);
                out.lag[j].add(delays);
            }
        }
        out
    }
    pub fn fit(&self, bill: &Ledger) -> Model {
        let rows = &bill.rows;
        let fall: [f64; 2] = std::array::from_fn(|j| Self::concentration(&self.fall, j));
        let lag: [f64; 2] = std::array::from_fn(|j| Self::concentration(&self.lag, j));
        Model {
            fall: std::array::from_fn(|j| {
                self.fall[j].estimate(rows[j].n, rows[j].falls, fall[j % 2])
            }),
            lag: std::array::from_fn(|j| {
                self.lag[j].estimate(rows[j].n, rows[j].delays, lag[j % 2])
            }),
        }
    }
}
