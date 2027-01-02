//! Compare every field on the host after the clock stops. Digests only identify runs.

use arbolearn::utility::{ActionEstimate, GeneralSum};
use arbolearn_device::{Columns, RevaluedRoot, VectorTargets};

pub type Payoff = GeneralSum<2>;
pub type Ranking = Vec<RevaluedRoot<Payoff, 3>>;

pub trait Words {
    fn emit(&self, out: &mut Vec<u64>);

    fn words(&self) -> Vec<u64> {
        let mut out = Vec::new();
        self.emit(&mut out);
        out
    }
}

fn floats(out: &mut Vec<u64>, values: &[f64]) {
    out.push(values.len() as u64);
    out.extend(values.iter().map(|&x| {
        assert!(x.is_finite());
        x.to_bits()
    }));
}

impl Words for Columns {
    fn emit(&self, out: &mut Vec<u64>) {
        out.extend([self.actions as u64, self.players as u64]);
        self.action.emit(out);
        out.push(self.visits.len() as u64);
        out.extend(self.visits.iter().copied().map(u64::from));
        for v in [
            &self.value,
            &self.improved,
            &self.policy_value,
            &self.qvalues,
        ] {
            floats(out, v);
        }
    }
}

impl Words for VectorTargets {
    fn emit(&self, out: &mut Vec<u64>) {
        out.extend([self.actions as u64, self.players as u64]);
        floats(out, &self.policy);
        floats(out, &self.value);
    }
}

impl Words for Vec<i64> {
    fn emit(&self, out: &mut Vec<u64>) {
        out.push(self.len() as u64);
        out.extend(self.iter().map(|&x| x as u64));
    }
}

impl Words for Vec<f64> {
    fn emit(&self, out: &mut Vec<u64>) {
        floats(out, self);
    }
}

impl Words for Ranking {
    fn emit(&self, out: &mut Vec<u64>) {
        out.push(self.len() as u64);
        for row in self {
            out.extend([
                u64::from(row.player),
                row.played as u64,
                row.branches.len() as u64,
            ]);
            for edge in &row.branches {
                out.extend([edge.action as u64, edge.visits, edge.prior.to_bits()]);
                floats(out, &edge.estimate.0);
                for value in edge.values {
                    floats(out, &value.0);
                }
            }
        }
    }
}

impl Words for Vec<ActionEstimate<Payoff>> {
    fn emit(&self, out: &mut Vec<u64>) {
        out.push(self.len() as u64);
        for estimate in self {
            floats(out, &estimate.value.0);
            floats(out, &estimate.q.0);
            floats(out, &[estimate.probability]);
        }
    }
}

pub fn equal(actual: &[u64], expected: &[u64], case: &str) {
    assert_eq!(actual.len(), expected.len(), "{case} wrong length");
    if let Some(i) = actual.iter().zip(expected).position(|(a, b)| a != b) {
        panic!(
            "{case} mismatch at {i} got {:016x}, expected {:016x}",
            actual[i], expected[i]
        );
    }
}

pub fn checksum(words: &[u64]) -> u64 {
    words.iter().fold(0xcbf29ce484222325, |h, x| {
        (h ^ x).wrapping_mul(0x100000001b3)
    })
}
