//! Offline cost references only. Enumerating support needs the true law.

use crate::{
    roll::{CAP, code},
    world::{State, World, feedback},
};

pub fn state(t: i32, i: usize) -> State {
    State {
        t,
        b: (i / 16) as i32,
        g: (i / 2 % 8) as i32,
        w: (i % 2) as i32,
    }
}

fn mean<F: FnMut(&mut World, State) -> f64>(
    model: &mut World,
    rate: u16,
    s: State,
    action: usize,
    mut value: F,
) -> f64 {
    let mut total = 0.;
    let warm = if s.w == 0 { 1 } else { 6 };
    for (d, mass) in [(0, 128), (128, 256), (384, 128 - rate), (511, rate)] {
        for (w, weight) in [(0, 8 - warm), (511, warm)] {
            let (next, cost) = model.step(s, action, [w << 7, d << 7]);
            total += f64::from(weight * mass) * (f64::from(cost) + value(model, next));
        }
    }
    total / 4096.
}

pub fn cold(model: &mut World, rate: u16, start: State) -> [f64; 8] {
    fn visit(model: &mut World, rate: u16, s: State, k: usize, memo: &mut [f64]) -> f64 {
        if k == 24 {
            return -3. * f64::from(s.b);
        }
        let i = (k - 1) * CAP + code(s);
        if memo[i].is_nan() {
            memo[i] = mean(model, rate, s, feedback(s), |w, next| {
                visit(w, rate, next, k + 1, memo)
            });
        }
        memo[i]
    }
    let mut memo = vec![f64::NAN; 23 * CAP];
    std::array::from_fn(|a| {
        mean(model, rate, start, a, |w, next| {
            visit(w, rate, next, 1, &mut memo)
        })
    })
}

pub fn table(model: &mut World, rate: u16, t: i32) -> Vec<[f64; 8]> {
    let mut future: [f64; CAP] = std::array::from_fn(|i| -3. * f64::from(state(0, i).b));
    let mut base = [0.; CAP];
    for k in (0..24).rev() {
        let hour = (t + k) % 24;
        // Previous output enters only through the additive ramp charge. Cancel it here and restore it below.
        for (i, x) in base.iter_mut().enumerate() {
            let s = state(hour, i);
            *x = mean(model, rate, s, s.g as usize, |_, next| future[code(next)]);
        }
        if k == 0 {
            break;
        }
        for (i, y) in future.iter_mut().enumerate() {
            let s = state(hour, i);
            let u = feedback(s) as i32;
            *y = base[code(State { g: u, ..s })] + f64::from((u - s.g).pow(2));
        }
    }
    (0..CAP)
        .map(|i| {
            let s = state(t, i);
            std::array::from_fn(|a| {
                let g = a as i32;
                base[code(State { g, ..s })] + f64::from((g - s.g).pow(2))
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_and_dense_agree() {
        let mut model = World::new(1, false, 0);
        let tab = table(&mut model, 1, 18);
        assert_eq!(model.calls, 24 * CAP * 8);
        for i in [0, 99, CAP - 1] {
            let s = state(18, i);
            let row = cold(&mut model, 1, s);
            for (x, y) in row.iter().zip(tab[i]) {
                assert!((x - y).abs() < 1e-8);
            }
        }
    }
}
