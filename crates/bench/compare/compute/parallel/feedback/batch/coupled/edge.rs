//! Compress the crossed terms using exact selection ranks and a rounded magnitude.
use arbolearn::rng::Rng;

#[derive(Clone, Copy, Debug)]
pub struct Update {
    pub plus: usize,
    pub minus: usize,
    pub mass: f64,
}

#[derive(Clone, Copy)]
struct Edge {
    i: usize,
    j: usize,
    a: u128,
    b: u128,
}

impl Edge {
    fn numerator(self) -> u128 {
        self.a.abs_diff(self.b)
    }

    fn magnitude(self) -> f64 {
        self.numerator() as f64 / (self.a as f64 + self.b as f64)
    }
}

fn zeros(mut bits: u32, rng: &mut Rng) -> bool {
    while bits >= 64 {
        if rng.next_u64() != 0 {
            return false;
        }
        bits -= 64;
    }
    bits == 0 || rng.next_u64() >> (64 - bits) == 0
}

fn bits(x: u128) -> u32 {
    u128::BITS - x.leading_zeros()
}

fn accept(x: u128, rng: &mut Rng) -> bool {
    let length = bits(x);
    if length <= 64 {
        u128::from(rng.next_u64() >> (64 - length)) < x
    } else {
        let word = (u128::from(rng.next_u64()) << 64) | u128::from(rng.next_u64());
        word >> (128 - length) < x
    }
}

fn choose(p: Edge, q: Edge, rng: &mut Rng) -> Option<Edge> {
    let left = p.numerator();
    let right = q.numerator();
    if left == 0 {
        return (right != 0).then_some(q);
    }
    if right == 0 {
        return Some(p);
    }
    let width = (bits(left) + bits(q.a.max(q.b))).max(bits(right) + bits(p.a.max(p.b)));
    loop {
        let (winner, x, y) = match rng.next_u64() >> 62 {
            0 => (p, left, q.a),
            1 => (p, left, q.b),
            2 => (q, right, p.a),
            _ => (q, right, p.b),
        };
        if zeros(width - bits(x) - bits(y), rng) && accept(x, rng) && accept(y, rng) {
            return Some(winner);
        }
    }
}

pub fn updates(
    pairs: &[[usize; 2]],
    student: &[u64],
    teacher: &[u64],
    rng: &mut Rng,
    mut emit: impl FnMut(Update),
) {
    let k = pairs.len();
    assert!(k >= 2);
    let edge = |i: usize, j: usize| Edge {
        i,
        j,
        a: u128::from(student[i]) * u128::from(teacher[j]),
        b: u128::from(teacher[i]) * u128::from(student[j]),
    };
    let mut combine = |l: usize, r: usize, weight: f64| {
        let [i, j] = pairs[l];
        let [a, b] = pairs[r];
        let p = edge(i, b);
        let q = edge(a, j);
        if let Some(w) = choose(p, q, rng) {
            let (plus, minus) = if w.a > w.b { (w.i, w.j) } else { (w.j, w.i) };
            emit(Update {
                plus,
                minus,
                mass: weight * (p.magnitude() + q.magnitude()) / (2.0 * k as f64),
            });
        }
    };
    let end = if k % 2 == 1 { k - 3 } else { k };
    for i in (0..end).step_by(2) {
        combine(i, i + 1, 2.0);
    }
    if end < k {
        combine(end, end + 1, 1.0);
        combine(end + 1, end + 2, 1.0);
        combine(end + 2, end, 1.0);
    }
}
