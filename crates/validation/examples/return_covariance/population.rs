//! Evaluate each frozen plan over the transition law. Only the calibration paths and fitted models use draws.

use super::{
    Cell, DEPTHS, GAMMA, LIMIT, Mdp, NonZeroUsize, Result, ReturnFit, ReturnPlan, Table, moments,
};
use arbolearn::utility::Backup;
use std::fmt::Write;

#[path = "coupling.rs"]
pub(super) mod coupling;

const K: usize = DEPTHS.len();
type Vector = [f64; K];
type Gram = [Vector; K];

#[derive(Clone, Default)]
struct Node {
    mean: Vector,
    perfect: Vector,
    gram: Gram,
    live: [f64; LIMIT + 1],
}

struct Law {
    gram: Gram,
    model: Vector,
    mean: Vector,
    live: [f64; LIMIT + 1],
}

fn at(table: &Table, t: usize, state: usize) -> Result<f64> {
    Ok(*table
        .get(t)
        .and_then(|row| row.get(state))
        .ok_or("missing state value")?)
}

// Track errors relative to the true remaining value. At decision t all coordinates that stopped earlier are zero. Conditional on a branch each remaining error is a fixed offset plus the discounted error in the child.
#[allow(clippy::indexing_slicing)] // Fixed bounds for K horizons and LIMIT decision indices.
fn evaluate(task: &Mdp, tail: &Mdp, truth: &Table, critic: &Table) -> Result<Law> {
    let mut after = vec![Node::default(); task.states()];
    let mut model = [0.; K];
    for t in (1..=LIMIT).rev() {
        let mdp = if t == 1 { task } else { tail };
        let mut before = vec![Node::default(); task.states()];
        for (s, node) in before.iter_mut().enumerate() {
            if t == 1 && s != task.start() {
                continue;
            }
            let start = at(truth, t - 1, s)?;
            let actions = mdp.legal(s).ok_or("unknown state")?;
            for &a in actions {
                for b in mdp.outcomes(s, a).ok_or("unknown action")? {
                    let p = b.probability / actions.len() as f64;
                    let child = after.get(b.next).ok_or("unknown child")?;
                    let terminal = mdp.legal(b.next).ok_or("unknown successor")?.is_empty();
                    let d = if terminal || t == LIMIT {
                        0.
                    } else {
                        GAMMA * b.discount
                    };
                    let edge = Backup {
                        reward: b.reward,
                        discount: d,
                    };
                    // Each live successor costs one full decision even
                    // when its contribution to value is heavily discounted.
                    if d > 0. {
                        node.live[t] += p;
                        for k in t + 1..=LIMIT {
                            node.live[k] += p * child.live[k];
                        }
                    }
                    let delta = edge.apply(at(truth, t, b.next)?) - start;
                    let stop = edge.apply(at(critic, t, b.next)?) - start;
                    let offset = DEPTHS.map(|depth| match depth.cmp(&t) {
                        std::cmp::Ordering::Less => 0.,
                        std::cmp::Ordering::Equal => stop,
                        std::cmp::Ordering::Greater => delta,
                    });
                    for (i, &x) in offset.iter().enumerate() {
                        if DEPTHS[i] < t {
                            continue;
                        }
                        node.mean[i] += p * (x + d * child.mean[i]);
                        node.perfect[i] += p * (delta + d * child.perfect[i]);
                        if t == 1 {
                            model[i] += 2. * p * stop * d * child.perfect[i];
                        }
                        for (j, &y) in offset.iter().enumerate() {
                            let mixed = x * child.mean[j] + y * child.mean[i];
                            node.gram[i][j] += p * (x * y + d * (mixed + d * child.gram[i][j]));
                        }
                    }
                }
            }
        }
        after = before;
    }
    let root = after.get(task.start()).ok_or("missing start")?;
    Ok(Law {
        gram: root.gram,
        model,
        mean: root.mean,
        live: root.live,
    })
}

fn dot(a: Vector, b: Vector) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn weights(plan: &ReturnPlan) -> Vector {
    let mut weights = [0.; K];
    for ((w, depth), (n, mass)) in weights.iter_mut().zip(DEPTHS).zip(plan.weights()) {
        assert_eq!(depth, n);
        *w = mass;
    }
    weights
}

struct Risk {
    mse: f64,
    gap: f64,
    change_squared: f64,
    model: f64,
    critic: f64,
}

impl Law {
    // Factor the second moment into at most K rank-one terms. Their sum is the production solver's quadratic up to a common scale. No independent optimization implementation is needed.
    #[allow(clippy::indexing_slicing)] // The pivot comes from enumerating the K rows of a K by K matrix.
    fn oracle(&self) -> Result<ReturnPlan> {
        let mut fit = ReturnFit::new(NonZeroUsize::try_from(LIMIT)?);
        let cold = fit.freeze();
        let mut matrix = self.gram;
        let scale = matrix.iter().flatten().map(|x| x.abs()).fold(0., f64::max);
        let tolerance = 128. * f64::EPSILON * scale;
        for _ in 0..K {
            let (pivot, peak) = matrix
                .iter()
                .enumerate()
                .map(|(i, row)| (i, row[i]))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .ok_or("empty Gram matrix")?;
            if peak <= tolerance {
                break;
            }
            let factor = matrix[pivot].map(|x| x / peak.sqrt());
            fit.observe(moments::profile(&cold, factor)?, 0.)?;
            for (row, x) in matrix.iter_mut().zip(factor) {
                for (entry, y) in row.iter_mut().zip(factor) {
                    *entry -= x * y;
                }
            }
        }
        assert!(matrix.iter().flatten().all(|x| x.abs() <= tolerance));
        Ok(fit.freeze())
    }

    fn score(&self, plan: &ReturnPlan) -> Risk {
        let weights = weights(plan);
        let product = self.gram.map(|row| dot(row, weights));
        let mse = dot(product, weights);
        let one = self.gram[0][0];
        let cross = 2. * (product[0] - one);
        let model = dot(weights, self.model);
        let best = product.into_iter().fold(f64::INFINITY, f64::min);
        Risk {
            mse,
            gap: 2. * (mse - best).max(0.),
            change_squared: mse - one - cross,
            model,
            critic: cross - model,
        }
    }
}

pub(super) const HEADER: &str = concat!(
    "task,seed,source,critic,label,train,truth,model_draws,critic_draws,train_steps,train_leaves,label_steps,n_step,",
    "one_mse,single_mse,full_mse,oracle_mse,oracle_gap,change_squared,model_cross,critic_cross,w1,w2,w4,w8,w13"
);

pub(super) fn report(
    task: &Mdp,
    model: &Mdp,
    exact: &Table,
    cells: Vec<Cell<'_>>,
) -> Result<Vec<String>> {
    let mut rows = Vec::new();
    for cell in cells {
        let tail = if cell.hybrid { model } else { task };
        let law = evaluate(task, tail, exact, cell.critic)?;
        let oracle = law.score(&law.oracle()?);
        let one = law.gram[0][0];
        let tolerance = 1e-10 * (1. + one);
        for snapshot in cell.snapshots {
            let plan = &snapshot.plan;
            let n = plan.n_step().get();
            let i = DEPTHS
                .iter()
                .position(|&d| d == n)
                .ok_or("bad selected depth")?;
            let single = *law
                .gram
                .get(i)
                .and_then(|row| row.get(i))
                .ok_or("missing risk")?;
            let risk = law.score(plan);
            assert!(risk.change_squared >= -tolerance);
            assert!(cell.hybrid || risk.model.abs() <= tolerance);
            assert!(cell.leaf != "exact" || risk.critic.abs() <= tolerance);
            assert!(oracle.mse - oracle.gap <= one.min(single).min(risk.mse) + tolerance);
            let mut row = format!("{},{},{n},{one},{single}", snapshot.key, snapshot.work);
            for x in [
                risk.mse,
                oracle.mse,
                oracle.gap,
                risk.change_squared,
                risk.model,
                risk.critic,
            ] {
                write!(row, ",{x}")?;
            }
            for (_, w) in plan.weights() {
                write!(row, ",{w}")?;
            }
            rows.push(row);
        }
    }
    assert_eq!(rows.len(), 36);
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::values;
    use arbolearn::rl::mdp::Branch;

    fn coin(first: Vec<Branch>, p: f64) -> Result<Mdp> {
        Ok(Mdp::new(
            0,
            vec![
                vec![first],
                vec![vec![Branch::new(p, 2, 1.), Branch::new(1. - p, 2, -1.)]],
                vec![vec![]],
            ],
        )?)
    }

    #[test]
    fn fixed_critic_and_shifted_coin_have_distinct_contributions() -> Result<()> {
        let task = coin(vec![Branch::new(1., 1, 0.)], 0.5)?;
        let tail = coin(vec![Branch::new(1., 1, 0.)], 1.)?;
        let exact = values(&task)?;
        let critic = vec![vec![2.; task.states()]; LIMIT + 1];
        // First estimate 1.8, later estimates ±0.9. The minimum is at first weight 0.2.
        let law = evaluate(&task, &task, &exact, &critic)?;
        let risk = law.score(&law.oracle()?);
        assert!((risk.mse - 0.648).abs() < 1e-12);
        assert!(risk.gap < 1e-12 && risk.model.abs() < 1e-12);
        // The fitted tail always returns +0.9, so all weight goes to a later estimate.
        let law = evaluate(&task, &tail, &exact, &critic)?;
        let risk = law.score(&law.oracle()?);
        assert!((risk.mse - 0.81).abs() < 1e-12);
        assert!((risk.change_squared - 0.81).abs() < 1e-12);
        assert!((risk.model - 3.24).abs() < 1e-12);
        assert!((risk.critic + 6.48).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn an_exact_critic_on_the_true_path_adds_only_discounted_variance() -> Result<()> {
        let first = [-1., 1.].map(|reward| Branch {
            discount: 0.3,
            ..Branch::new(0.5, 1, reward)
        });
        let task = coin(first.to_vec(), 0.5)?;
        let exact = values(&task)?;
        let law = evaluate(&task, &task, &exact, &exact)?;
        let mut fit = ReturnFit::new(NonZeroUsize::try_from(LIMIT)?);
        fit.observe(moments::profile(&fit.freeze(), [1., 1., 1., 1., 0.])?, 0.)?;
        let risk = law.score(&fit.freeze());
        assert!((risk.mse - 1. - 0.27_f64.powi(2)).abs() < 1e-12);
        assert!(risk.model.abs() + risk.critic.abs() < 1e-12);
        assert!((law.score(&law.oracle()?).mse - 1.).abs() < 1e-12);
        Ok(())
    }
}
