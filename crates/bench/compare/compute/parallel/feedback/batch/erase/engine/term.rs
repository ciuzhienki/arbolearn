//! First two terminal labels conditional on support only.
use super::LIMIT;

pub(super) struct Moments {
    pub first: [f64; LIMIT],
    pub joint: [[f64; LIMIT]; LIMIT],
}

impl Moments {
    pub fn new(c: &[u64], k: usize) -> Self {
        let mut out = Self {
            first: [0.; LIMIT],
            joint: [[0.; LIMIT]; LIMIT],
        };
        let r = c.len();
        if r == 1 {
            out.first[0] = 1.;
            out.joint[0][0] = 1.;
            return out;
        }
        let pairs = (k * (k - 1)) as f64;
        if k == r {
            for i in 0..r {
                out.first[i] = 1. / k as f64;
                for j in 0..r {
                    if i != j {
                        out.joint[i][j] = 1. / pairs;
                    }
                }
            }
            return out;
        }
        // Remove the compulsory copy of every label. Only the k-r surplus
        // copies remain. Normalize the masses within the support.
        let n = k - r;
        let total = c.iter().map(|&v| v as f64).sum::<f64>();
        let mut poly = [[1.; LIMIT]; LIMIT];
        for (i, &count) in c.iter().enumerate() {
            let q = count as f64 / total;
            for j in 1..=n {
                poly[i][j] = poly[i][j - 1] * q / (j + 1) as f64;
            }
        }
        // Insert factorial moments of multiplicities in the same polynomial.
        let coefficient = |a: usize, b: usize| {
            let mut sums = [0.; LIMIT];
            sums[0] = 1.;
            for (i, row) in poly[..r].iter().enumerate() {
                let mut next = [0.; LIMIT];
                for extra in 0..=n {
                    let mut weight = row[extra];
                    if a == i {
                        weight *= (extra + 1) as f64;
                    }
                    if b == i {
                        weight *= (extra + usize::from(a != b)) as f64;
                    }
                    for j in 0..=n - extra {
                        next[extra + j] += sums[j] * weight;
                    }
                }
                sums = next;
            }
            sums[n]
        };
        let norm = coefficient(r, r);
        for i in 0..r {
            out.first[i] = coefficient(i, r) / (norm * k as f64);
            for j in 0..=i {
                let z = coefficient(i, j) / (norm * pairs);
                out.joint[i][j] = z;
                out.joint[j][i] = z;
            }
        }
        out
    }

    pub fn fill(&self, matrix: &mut [f64], width: usize, r: usize) {
        // Slot zero records the still unassigned terminal.
        for j in 0..width - 1 {
            let a = matrix[(j + 1) * width];
            let b = matrix[j + 1];
            for i in 0..r {
                matrix[(j + 1) * width + i + 1] += a * self.first[i];
                matrix[(i + 1) * width + j + 1] += b * self.first[i];
            }
            matrix[(j + 1) * width] = 0.;
            matrix[j + 1] = 0.;
        }
        let w = matrix[0];
        for i in 0..r {
            for j in 0..r {
                matrix[(i + 1) * width + j + 1] += w * self.joint[i][j];
            }
        }
        matrix[0] = 0.;
    }
}
