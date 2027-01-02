//! Evaluate a frozen policy by conditioning backward on each primitive and the active command.

use super::task::{HORIZON, Law};

#[derive(Clone, Copy, Default)]
struct Value {
    reward: f64,
    goal: f64,
    any: f64,
    count: f64,
    reset: f64,
    stay: f64,
}

impl Value {
    fn add(&mut self, weight: f64, row: Self) {
        self.reward += weight * row.reward;
        self.goal += weight * row.goal;
        self.any += weight * row.any;
        self.count += weight * row.count;
        self.reset += weight * row.reset;
        self.stay += weight * row.stay;
    }
}

pub fn evaluate(law: &Law, policy: &[usize]) -> [f64; 11] {
    let task = law.task;
    let (n, reset) = (task.live(), task.reset());
    let mut before = vec![Value::default(); 2 * n];
    before[reset].stay = 1.;
    let mut current = before.clone();
    let mut edges = Vec::new();
    for i in 0..2 * n {
        let s = i % n;
        let skill = i >= n || policy[s] == task.primitives();
        if i >= n && !task.skill(s) {
            continue;
        }
        for (step, p) in law.edges(s, if skill { 1 } else { policy[s] }) {
            if p > 0. {
                let to = step.dest + n * usize::from(skill && !step.fell && task.skill(step.dest));
                edges.push((i, to, step, p));
            }
        }
    }
    for _ in 0..HORIZON {
        current.fill(Value::default());
        for &(i, to, step, p) in &edges {
            let mut next = if step.dest == n {
                Value {
                    goal: 1.,
                    ..Value::default()
                }
            } else {
                before[to]
            };
            next.reward += step.reward();
            if step.fell {
                next.any = 1.;
                next.count += 1.;
            }
            if i % n == reset {
                next.reset += 1.;
            }
            if i % n != reset || step.dest != reset {
                next.stay = 0.;
            }
            current[i].add(p, next);
        }
        std::mem::swap(&mut current, &mut before);
    }
    let r = before[reset];
    let mut u = Value::default();
    for &value in &before[..n] {
        u.add(1. / n as f64, value);
    }
    [
        r.reward,
        r.goal,
        r.any,
        r.count - r.any,
        r.reset,
        r.stay,
        u.reward,
        u.goal,
        u.any,
        u.count - u.any,
        u.reset,
    ]
}

#[cfg(test)]
mod tests {
    use super::super::task::Task;
    use super::*;

    #[test]
    fn repeated_falls_and_stalling_have_different_counts() {
        let cliff = Law {
            task: Task::Cliff,
            level: 0.7,
        };
        let score = evaluate(&cliff, &[2; 37]);
        assert!((score[0] + 1014.4).abs() < 1e-9);
        assert!((score[2] + score[3] - 9.6).abs() < 1e-9);
        assert!((score[2] - (1. - 0.85f64.powi(64))).abs() < 1e-9);
        assert!((score[4] - 64.).abs() < 1e-12 && score[5] == 1.);
        let bridge = Law {
            task: Task::Bridge,
            level: 1.,
        };
        assert_eq!(
            evaluate(&bridge, &[2; 18])[..6],
            [-64., 0., 0., 0., 64., 1.]
        );
        assert_eq!(
            evaluate(&bridge, &[3; 18])[..6],
            [-460., 0., 1., 3., 4., 0.]
        );
    }
}
