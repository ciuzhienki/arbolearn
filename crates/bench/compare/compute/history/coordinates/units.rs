//! Integer arithmetic for ticks of 1/800 and discounts in eighths.
use super::{Entry, TRAIN};
pub const PREFIX: usize = 24 * TRAIN;
const ENCODINGS: [(i64, i64); 4] = [(1, 0), (100, 0), (1, -1), (8, 0)];

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs()
}

#[derive(Clone, Copy)]
pub struct Map {
    a: i64,
    shift: i64,
    scale: i64,
    project: i64,
    denominator: i64,
}

impl Map {
    pub fn fit(data: &[Entry], index: usize) -> Option<Self> {
        let (a, c) = ENCODINGS[index % 4];
        let shift = 100 * c;
        let r = |row: &Entry| a * row.ticks + shift * row.u;
        let prefix = &data[..PREFIX];
        let (scale, project, denominator) = match index / 4 {
            0 => (1, 0, 800),
            1 => (1, 0, prefix.iter().map(|row| r(row).abs()).max()?),
            arm @ (2 | 3) => {
                let v: i64 = prefix.iter().map(|row| row.u * row.u).sum();
                let n: i64 = prefix.iter().map(|row| row.u * r(row)).sum();
                let m = prefix
                    .iter()
                    .map(|row| (v * r(row) - n * row.u).abs())
                    .max()?;
                if v == 0 || m == 0 {
                    return None;
                }
                if arm == 2 {
                    (v, n, m)
                } else {
                    let mut den = 800 * v;
                    while den < m {
                        den *= 2;
                    }
                    let mut factor = 1;
                    while den >= 2 * m * factor {
                        factor *= 2;
                    }
                    (factor * v, factor * n, den)
                }
            }
            _ => unreachable!(),
        };
        (denominator > 0).then_some(Self {
            a,
            shift,
            scale,
            project,
            denominator,
        })
    }

    // Only the map on original ticks is used to find equivalent requests.
    pub fn key(self) -> [i64; 3] {
        let coeff = [
            self.a * self.scale,
            self.shift * self.scale - self.project,
            self.denominator,
        ];
        let g = coeff.into_iter().fold(0, gcd);
        coeff.map(|x| x / g)
    }

    pub fn apply(self, row: &Entry) -> f32 {
        let transformed = self.a * row.ticks + self.shift * row.u;
        let num = transformed * self.scale - self.project * row.u;
        let g = gcd(num, self.denominator);
        ((num / g) as f64 / (self.denominator / g) as f64) as f32
    }
}
