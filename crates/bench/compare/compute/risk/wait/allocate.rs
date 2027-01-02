// Allocation operates only on the paid prefixes of the bank.

use self::Schedule::{Check, Fixed, Graph, Menu, Occupied, Wide};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Schedule {
    Fixed(usize),
    Graph,
    Occupied,
    Menu,
    Check,
    Wide,
}

fn priorities(rows: &[Row], p: usize, reset: usize, action: &[usize], mode: Schedule) -> Vec<f64> {
    let n = action.len();
    let indices: Vec<_> = action.iter().enumerate().map(|(s, a)| s * p + a).collect();
    let graph: Vec<_> = indices.iter().map(|&j| rows[j].support).collect();
    let good = route(&graph);
    let mut mass = vec![0.; n + 1];
    mass[reset] = 1.;
    let mut visits = vec![0.; n];
    let mut next = mass.clone();
    for _ in 0..64 {
        next.fill(0.);
        for (s, &i) in indices.iter().enumerate() {
            visits[s] += mass[s];
            let r = &rows[i];
            for &j in &r.next {
                next[j] += mass[s] / r.next.len() as f64;
            }
        }
        std::mem::swap(&mut mass, &mut next);
    }
    let mut weights = vec![0.; rows.len()];
    for (s, menu) in rows.chunks_exact(p).enumerate() {
        if mode == Occupied {
            weights[indices[s]] = visits[s];
        } else if good & (1 << s) == 0 || menu.iter().any(|r| r.hits > 0) {
            weights[s * p..(s + 1) * p].fill(visits[s]);
        }
    }
    weights
}

fn checks(rows: &[Row], p: usize, flag: &mut [bool]) {
    for (s, menu) in rows.chunks_exact(p).enumerate() {
        let warning = menu.iter().any(|r| r.hits > 0)
            && !menu.iter().any(|r| r.hits == 0 && r.support != 1 << s);
        for (a, r) in menu.iter().enumerate() {
            flag[s * p + a] = warning && r.hits == 0;
        }
    }
}

pub struct Paid {
    rows: Vec<Row>,
    p: usize,
    trace: Vec<u8>,
    missing: u32,
    pub provisional: usize,
    pub scans: usize,
    pub checks: usize,
    pub probes: usize,
}

fn anchor_wait(r: &mut Row, s: usize) {
    if r.hits == 0 && r.support == 1 << s {
        r.cost = 1. + 99. / 16.;
    }
}
impl Paid {
    pub fn read(&self, anchor: bool) -> Plan {
        let mut fit = Plan {
            trace: self.trace.clone(),
            missing: self.missing,
            ..Plan::default()
        };
        let mut rows = self.rows.clone();
        if anchor {
            for (i, r) in rows.iter_mut().enumerate() {
                anchor_wait(r, i / self.p);
            }
        }
        finite(&rows, self.p, &mut fit);
        fit
    }
}

pub fn spend(
    p: usize,
    reset: usize,
    order: &[usize],
    extra: usize,
    mode: Schedule,
    mut draw: impl FnMut(usize, usize) -> u8,
) -> Paid {
    let k = order.len();
    let n = k / p;
    let mut base = Plan::default();
    let mut rows = collect(p, order, Some(0), false, &mut draw, &mut base);
    let mut scans = base.scans;
    let provisional = matches!(mode, Occupied | Menu | Check | Wide);
    let w = if provisional {
        finite(&rows, p, &mut base);
        scans = base.scans + 1;
        priorities(&rows, p, reset, &base.repaired, mode)
    } else {
        vec![0.; k]
    };
    let mut graph = vec![0; n];
    for (i, r) in rows.iter().enumerate() {
        graph[i / p] |= r.support;
    }
    let reserve = match mode {
        Fixed(1) => extra.div_ceil(2),
        Fixed(2) | Occupied => extra,
        Fixed(0) | Menu | Graph | Check | Wide => 0,
        _ => unreachable!(),
    };
    let mut trace = Vec::new();
    let mut urgent = vec![false; k];
    let mut probes = 0;
    for step in 0..extra {
        if matches!(mode, Check | Wide) {
            checks(&rows, p, &mut urgent);
            if mode == Check {
                for (u, &v) in urgent.iter_mut().zip(&w) {
                    *u &= v > 0.;
                }
            }
        }
        let good = if matches!(mode, Fixed(_)) {
            0
        } else {
            scans += 1;
            route(&graph)
        };
        let priority = |i: usize| {
            let t = rows[i].next.len();
            if urgent[i] || (step < reserve && i / p == reset) {
                (0, 0., t)
            } else if w[i] > 0. {
                (1, -w[i] / (1 + t) as f64, 0)
            } else {
                (2 + u8::from(good & (1 << (i / p)) != 0), 0., t)
            }
        };
        let &i = order
            .iter()
            .filter(|&&j| rows[j].next.len() < 8)
            .min_by(|&&a, &&b| priority(a).partial_cmp(&priority(b)).unwrap())
            .unwrap();
        probes += usize::from(urgent[i]);
        let count = rows[i].next.len();
        rows[i].add(draw(i, count));
        graph[i / p] |= rows[i].support;
        trace.push(i as u8);
    }
    let missing = (n + 1) as u32 - route(&graph).count_ones();
    Paid {
        rows,
        p,
        trace,
        missing,
        provisional: usize::from(provisional),
        scans: scans + 1,
        checks: if matches!(mode, Check | Wide) {
            extra
        } else {
            0
        },
        probes,
    }
}
