//! Fixed controller, sampling laws and explicit separation of public records.
pub type I = i128;
pub const Q: I = 65536;
pub const R: I = 4 * Q;
pub const D: I = Q * R;
pub const UNIT: I = 24 * Q;
pub const WORDS: usize = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Design {
    Independent,
    Global,
    Strata,
    Both,
    Common,
    SharedStrata,
    Systematic,
    Residual,
    ResidualStrata,
    ResidualCommon,
    ResidualBoth,
    Mirror,
}
use Design::*;

pub const PLANS: [Design; 12] = [
    Independent,
    Global,
    Strata,
    Both,
    Common,
    SharedStrata,
    Systematic,
    Residual,
    ResidualStrata,
    ResidualCommon,
    ResidualBoth,
    Mirror,
];

pub const LABELS: [&str; 12] = [
    "I",
    "G",
    "S",
    "SG",
    "C",
    "SC",
    "Systematic",
    "RI",
    "RS",
    "RC",
    "RSC",
    "Mirror",
];

impl Design {
    pub fn uses_residual(self) -> bool {
        matches!(
            self,
            Residual | ResidualStrata | ResidualCommon | ResidualBoth | Mirror
        )
    }

    pub fn indices(self, slot: usize, raw: &[I; WORDS]) -> (I, I) {
        let paired = matches!(
            self,
            Common | SharedStrata | Systematic | ResidualCommon | ResidualBoth | Mirror
        );
        let j = slot % 2;
        let source = if self == Systematic {
            0
        } else if paired {
            j
        } else {
            slot
        };
        let rank = raw[source];
        let mut rank = match self {
            Strata | Both | SharedStrata | Systematic | ResidualStrata | ResidualBoth | Mirror => {
                j as I * D / 2 + rank / 2
            }
            _ => rank,
        };
        if self == Mirror && slot >= 2 {
            rank = D - 1 - rank;
        }
        let shock = match self {
            Global | Both => raw[4],
            Systematic => (raw[4] + j as I * D / 2) % D,
            _ => raw[source + 4],
        };
        (rank, shock)
    }
}

#[derive(Clone, Copy)]
pub struct Task {
    pub tilt: I,
    pub direction: I,
    pub edge: bool,
}

#[derive(Clone, Copy)]
pub struct Record {
    pub bin: I,
    pub y: I,
}

#[derive(Clone, Copy)]
pub struct Path {
    bin: I,
    location_cost: I,
    impulse: I,
}

impl Path {
    /// The estimate receives only the displacement and the total observed return.
    pub fn expose(self, shift: I, sigma: I) -> Record {
        Record {
            bin: self.bin,
            y: shift - self.location_cost + self.impulse * sigma,
        }
    }
}

pub fn cumulative(k: I, signed_tilt: I, residual: bool) -> I {
    if !residual {
        return R * k + signed_tilt * k * (k - Q);
    }
    if signed_tilt > 0 {
        16 * (k - Q / 2).max(0).pow(2)
    } else {
        D - 16 * (Q / 2 - k).max(0).pow(2)
    }
}

pub fn inverse(rank: I, tilt: I, residual: bool) -> I {
    assert!((0..D).contains(&rank));
    let mut first = 0;
    let mut end = Q;
    while end - first > 1 {
        let mid = first + (end - first) / 2;
        if cumulative(mid, tilt, residual) <= rank {
            first = mid;
        } else {
            end = mid;
        }
    }
    assert!(cumulative(first, tilt, residual) <= rank);
    assert!(rank < cumulative(end, tilt, residual));
    first
}

fn advance(task: Task, bin: I, shock: I) -> Path {
    let mut x = 2 * bin + 1 - Q;
    let target = task.direction * Q / 2;
    let left = if task.edge { 18 } else { 9 } * Q / 32;
    let mut gate = 0;
    let mut cost = 0;
    for step in 1..=24 {
        x += (target - x).clamp(-Q / 32, Q / 32);
        cost += (x - target).abs();
        if step == 10 {
            gate = I::from((left..left + Q / 16).contains(&(task.direction * x)));
        }
    }
    let impulse = I::from(shock < D / 8);
    Path {
        bin,
        location_cost: cost + 2 * gate * UNIT,
        impulse: (1 + 4 * gate) * (1 - 8 * impulse) * (UNIT / 32),
    }
}

pub fn generate(task: Task, plan: Design, words: &[I; WORDS]) -> [Path; 4] {
    std::array::from_fn(|slot| {
        let (rank, shock) = plan.indices(slot, words);
        let tilt = if slot < 2 { task.tilt } else { -task.tilt };
        advance(task, inverse(rank, tilt, plan.uses_residual()), shock)
    })
}
