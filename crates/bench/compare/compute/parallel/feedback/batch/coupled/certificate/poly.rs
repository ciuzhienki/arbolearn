//! Homogeneous polynomials in six variables, in lexicographic exponent order.
use std::collections::BTreeMap;

pub type Terms = BTreeMap<u32, Vec<i128>>;
type Exponents = [usize; 6];

const fn pascal() -> [[u32; 6]; 40] {
    let mut result = [[0; 6]; 40];
    let mut n = 0;
    while n < 40 {
        result[n][0] = 1;
        let mut k = 1;
        while k <= n && k < 6 {
            result[n][k] = result[n - 1][k] + result[n - 1][k - 1];
            k += 1;
        }
        n += 1;
    }
    result
}

const CHOOSE: [[u32; 6]; 40] = pascal();

fn rank(powers: Exponents, mut degree: usize) -> u32 {
    let mut index = 0;
    for i in 0..5 {
        let left = 5 - i;
        index += CHOOSE[degree + left][left] - CHOOSE[degree - powers[i] + left][left];
        degree -= powers[i];
    }
    assert_eq!(degree, powers[5]);
    index
}

pub fn enumerate(degree: usize, mut visit: impl FnMut(Exponents)) {
    fn next(e: &mut Exponents, i: usize, remaining: usize, visit: &mut impl FnMut(Exponents)) {
        if i == 5 {
            e[i] = remaining;
            visit(*e);
        } else {
            for k in 0..=remaining {
                e[i] = k;
                next(e, i + 1, remaining - k, visit);
            }
        }
    }
    next(&mut [0; 6], 0, degree, &mut visit);
}

pub struct Layers(Vec<Vec<[u32; 6]>>);

impl Layers {
    pub fn new() -> Self {
        let mut layers = Vec::new();
        for d in 0..34 {
            let mut layer = Vec::new();
            enumerate(d, |powers| {
                assert_eq!(rank(powers, d) as usize, layer.len());
                layer.push(std::array::from_fn(|i| {
                    let mut higher = powers;
                    higher[i] += 1;
                    rank(higher, d + 1)
                }));
            });
            assert_eq!(layer.len(), CHOOSE[d + 5][5] as usize);
            layers.push(layer);
        }
        Self(layers)
    }

    pub fn zeros(&self, degree: usize) -> Vec<i128> {
        vec![0; CHOOSE[degree + 5][5] as usize]
    }

    pub fn expand(&self, index: usize, masks: &[u8], weight: i128, out: &mut [i128]) {
        if let Some((&mask, rest)) = masks.split_first() {
            let next = self.0[4 - masks.len()][index];
            for (i, &j) in next.iter().enumerate() {
                if mask & (1 << i) != 0 {
                    self.expand(j as usize, rest, weight, out);
                }
            }
        } else {
            out[index] += weight;
        }
    }

    fn multiply(&self, from: &[i128], to: &mut [i128], degree: usize, factors: [i128; 6]) {
        assert_eq!(from.len(), self.0[degree].len());
        for (&value, row) in from.iter().zip(&self.0[degree]) {
            if value != 0 {
                for i in 0..6 {
                    if factors[i] != 0 {
                        to[row[i] as usize] += value * factors[i];
                    }
                }
            }
        }
    }

    pub fn clear(&self, mut terms: Terms) -> Vec<i128> {
        let mut degree = 4;
        for b in (1..6).rev() {
            for a in (0..b).rev() {
                let edge = b * (b - 1) + 2 * a;
                let mut next = Terms::new();
                let mut mid = self.zeros(degree + 1);
                for (pattern, poly) in terms {
                    let exponent = pattern >> edge;
                    assert!(exponent <= 2);
                    let rest = pattern - (exponent << edge);
                    let out = next.entry(rest).or_insert_with(|| self.zeros(degree + 2));
                    // For W_ab^k multiply by (t_b-t_a)^k (t_b+t_a)^(2-k).
                    let factor = |numerator| {
                        std::array::from_fn(|i| {
                            if i <= a {
                                if numerator { 0 } else { 2 }
                            } else {
                                i128::from(i <= b)
                            }
                        })
                    };
                    mid.fill(0);
                    self.multiply(&poly, &mut mid, degree, factor(exponent >= 1));
                    self.multiply(&mid, out, degree + 1, factor(exponent == 2));
                }
                terms = next;
                degree += 2;
            }
        }
        assert_eq!(degree, 34);
        assert_eq!(terms.len(), 1);
        terms.remove(&0).unwrap()
    }
}
