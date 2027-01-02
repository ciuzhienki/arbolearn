// A development calculation using only the public scorer and ordinary value iteration.
// Class closure deliberately uses a simple relabeling reference.

fn classes(model: &Mdp) -> Result<(Vec<usize>, bool, f64, f64)> {
    let n = model.states();
    let mut groups: Vec<_> = (0..n).collect();
    let mut full = true;
    let mut error = f64::EPSILON;
    let mut reward = 0f64;
    let mut to = vec![];
    for s in 0..n {
        let mut next = vec![];
        for &a in model.legal(s).unwrap() {
            let law = model.outcomes(s, a).unwrap();
            let mut mass = 0.;
            for edge in law {
                mass += edge.probability;
                full &= edge.discount == 1.;
                reward = reward.max(edge.reward.abs());
                next.push(edge.next);
            }
            if law.len() > 1 {
                error = error
                    .max((mass - 1.).abs())
                    .max(law.len() as f64 * f64::EPSILON);
            }
        }
        full &= !next.is_empty();
        to.push(next);
    }
    if full {
        loop {
            let mut changed = false;
            let mut first = vec![None; n];
            for (s, edges) in to.iter().enumerate() {
                let anchor = *first[groups[s]].get_or_insert(edges[0]);
                for &child in edges {
                    let l = groups[anchor];
                    let r = groups[child];
                    if l != r {
                        changed = true;
                        for c in &mut groups {
                            if *c == r {
                                *c = l;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    } else {
        groups.fill(0);
    }
    Ok((groups, full, 32. * error, reward))
}

fn span(classes: &[usize], full: bool, v: &[f64], z: &[f64]) -> f64 {
    let (low, high) = if full {
        (f64::INFINITY, f64::NEG_INFINITY)
    } else {
        (0., 0.)
    };
    let mut bounds = vec![(low, high); v.len()];
    let mut width = 0f64;
    for ((&i, &from), &to) in classes.iter().zip(v).zip(z) {
        let x = to - from;
        let (lo, hi) = &mut bounds[i];
        *lo = lo.min(x.next_down());
        *hi = hi.max(x.next_up());
        width = width.max((*hi - *lo).next_up());
    }
    width
}

fn coverage(seed: u64, case: &str) -> Result<()> {
    let (model, _) = current::draw(case, seed)?;
    let gamma = 0.9f64;
    let limit = match case {
        "cycle" => 32,
        "storage" | "shuffled" | "variable" => 96,
        "queue" | "overhaul" | "narrow" | "sparse" => 128,
        _ => 1024,
    };
    let solution = model.value_iteration(gamma, 1e-12, limit)?;
    let n = model.states();
    let mut rows = 0;
    let mut edges = 0;
    let mut best = 0;
    for s in 0..n {
        for &a in model.legal(s).unwrap() {
            rows += 1;
            let count = model.outcomes(s, a).unwrap().len();
            edges += count;
            if solution.actions[s] != Some(a) {
                best += count;
            }
        }
    }
    let (class, full, k, reward) = classes(&model)?;
    let global = vec![0; n];
    let discount = (1. - gamma).next_down();
    let mut selected = vec![[false; 2]; n];
    let mut v = vec![0.; n];
    let mut next = v.clone();
    let mut gap = vec![(0., 0, 0); n];
    for t in 0..=80.min(solution.sweeps) {
        let anchor = [10, 20, 40, 80].contains(&t);
        for (s, q) in next.iter_mut().enumerate() {
            let mut max = f64::NEG_INFINITY;
            let mut second = f64::NEG_INFINITY;
            let mut total = 0;
            let mut count = 0;
            let actions = model.legal(s).unwrap();
            for &a in actions {
                let value = model.action_value(s, a, gamma, &v)?;
                let len = model.outcomes(s, a).unwrap().len();
                total += len;
                if value > max {
                    second = max;
                    max = value;
                    count = len;
                } else {
                    second = second.max(value);
                }
            }
            *q = if actions.is_empty() { 0. } else { max };
            if anchor && !actions.is_empty() {
                gap[s] = (max - second, total - count, actions.len() - 1);
            }
        }
        if anchor && t < solution.sweeps {
            let m = v.iter().fold(
                (reward / (discount - k).next_down())
                    .next_up()
                    .max(f64::MIN_POSITIVE),
                |a, x| a.max(x.abs()),
            );
            for (index, method) in [&global, &class].into_iter().enumerate() {
                let sigma = span(method, full, &v, &next);
                let w =
                    (gamma.mul_add(sigma, (2. * k * m).next_up()).next_up() / discount).next_up();
                let (mut solved, mut saved, mut branches, mut fresh) = (0, 0, 0, 0);
                for (s, &(distance, c, l)) in gap.iter().enumerate() {
                    if distance > w && !selected[s][index] {
                        fresh += c;
                        selected[s][index] = true;
                    }
                    if selected[s][index] {
                        solved += 1;
                        saved += l;
                        branches += c;
                    }
                }
                println!(
                    "{seed} {case} {} {n} {rows} {edges} {best} {t} {index} {solved} {saved} {branches} {fresh} {sigma} {w}",
                    solution.sweeps
                );
            }
        }
        std::mem::swap(&mut v, &mut next);
    }
    Ok(())
}

fn main() -> Result<()> {
    for seed in 1..=8 {
        for name in [
            "lake", "stock", "cycle", "ties", "outlier", "storage", "shuffled", "thin", "offset",
            "variable", "queue", "overhaul", "narrow", "sparse",
        ] {
            coverage(seed, name)?;
        }
    }
    Ok(())
}
