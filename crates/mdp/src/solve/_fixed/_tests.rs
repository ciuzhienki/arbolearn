use super::*;
use crate::Solution;

fn law(to: usize, reward: f64) -> Vec<Branch> {
    vec![Branch::new(0.5, to, reward); 2]
}

fn row(to: usize, reward: f64) -> Vec<Vec<Branch>> {
    let mut list = vec![law(to, reward - 1.); 6];
    list[4] = law(to, reward);
    list
}

fn compare(model: &Mdp, gamma: f64, limit: usize) -> Solution {
    let dense = model.dense_value_iteration(gamma, 0., limit).unwrap();
    let result = model.value_iteration(gamma, 0., limit).unwrap();
    assert_eq!(result.sweeps, dense.sweeps);
    assert_eq!(result.actions, dense.actions);
    assert_eq!(result.residual.to_bits(), dense.residual.to_bits());
    assert_eq!(result.values.len(), dense.values.len());
    for (x, y) in result.values.iter().zip(dense.values) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    result
}

fn first(model: &Mdp) -> Fixed {
    let v = vec![0.; model.states()];
    let mut proof = Fixed::new(model, &v, 0.9).unwrap();
    proof
        .apply(
            model,
            &mut vec![None; v.len()],
            &v,
            0.9,
            &mut v.clone(),
            true,
        )
        .unwrap();
    proof
}

#[test]
fn periodic_drift_cancels_within_a_closed_class() {
    let mut table = vec![row(2, 1.), row(3, 1.), row(0, -1.), row(1, -1.)];
    table[0][0] = law(3, 0.);
    let model = Mdp::new(0, table).unwrap();
    let proof = first(&model);
    let ids: Vec<_> = proof.classes.iter().map(|c| c.parent).collect();
    assert_eq!(ids[0], ids[1]);
    assert_eq!(ids[2], ids[3]);
    assert_ne!(ids[0], ids[2]);
    assert!(proof.active && proof.gaps.iter().all(|x| x.is_infinite()));
    for limit in [1, 9, 10, 11, 12, 20, 40, 1024] {
        assert_eq!(compare(&model, 0.9, limit).actions, [Some(4); 4]);
    }
}

#[test]
fn joining_states_also_joins_their_successors_in_either_visit_order() {
    // The alternatives at the fork have the same first increment. The delayed reward on the initially losing branch must prevent a certificate.
    for [s, x, y, u, w] in [[0, 1, 2, 3, 4], [4, 0, 1, 2, 3], [1, 0, 2, 3, 4]] {
        let mut table = vec![row(0, 0.); 5];
        table[s] = row(y, 1.);
        table[s][2] = law(x, 0.);
        table[x] = row(u, 0.);
        table[y] = row(w, 0.);
        table[u] = row(u, 1.);
        table[w] = row(w, 0.);
        let model = Mdp::new(s, table).unwrap();
        let proof = first(&model);
        assert_eq!(proof.classes[u].parent, proof.classes[w].parent);
        assert!(proof.gaps[s].is_finite());
        assert_eq!(compare(&model, 0.9, 1).actions[s], Some(4));
        assert_eq!(compare(&model, 0.9, 64).actions[s], Some(2));
    }
}

#[test]
fn a_variable_discount_or_a_terminal_adds_the_zero_increment() {
    for terminal in [true, false] {
        let mut states = vec![row(1, 1.), row(1, 1.)];
        states[0][1] = law(1, 0.);
        if terminal {
            states.push(vec![vec![]; 6]);
            states[0][4] = law(2, 1.);
        } else {
            for b in &mut states[0][4] {
                b.discount = 0.;
            }
        }
        let model = Mdp::new(0, states).unwrap();
        let proof = first(&model);
        assert!(proof.include_zero && proof.gaps[0].is_finite());
        assert_eq!(compare(&model, 0.9, 64).actions[0], Some(0));
    }
}

#[test]
fn a_later_rounding_tie_restores_the_first_action() {
    let mut table = vec![row(1, 1.), row(1, 1.)];
    table[0][0] = law(1, 1_f64.next_down());
    let model = Mdp::new(0, table).unwrap();
    assert!(first(&model).gaps[0].is_finite());
    assert_eq!(compare(&model, 0.9, 64).actions[0], Some(0));
}

#[test]
fn unresolved_rows_can_reverse_after_the_tenth_update() {
    let mut table = vec![row(1, 1.), row(1, 0.125), row(2, 0.)];
    table[0][4] = law(2, 1.);
    let model = Mdp::new(0, table).unwrap();
    assert_eq!(compare(&model, 0.9, 11).actions[0], Some(4));
    assert_eq!(compare(&model, 0.9, 32).actions[0], Some(0));
    assert_eq!(compare(&model, 0.9, 1024).actions[0], Some(0));
}

#[test]
fn guard_covers_even_an_overflowing_loser() {
    let unit = 2_f64.powi(1016);
    let mut actions = vec![law(0, -unit); 6];
    actions[0] = law(0, -240. * unit);
    let model = Mdp::new(0, vec![actions]).unwrap();
    assert!(Fixed::new(&model, &[0.], 0.99).is_none());
    assert!(compare(&model, 0.99, 11).values[0].is_finite());
    assert_eq!(
        model.dense_value_iteration(0.99, 0., 32).unwrap_err(),
        Error::NonFinite
    );
    assert_eq!(
        model.value_iteration(0.99, 0., 32).unwrap_err(),
        Error::NonFinite
    );

    let live = Mdp::new(0, vec![row(0, 1.)]).unwrap();
    for g in [0., 1_f64.next_down(), 1.] {
        assert!(Fixed::new(&live, &[0.], g).is_none());
        compare(&live, g, 64);
    }
    let small = Mdp::new(0, vec![vec![law(0, 1.); 3]]).unwrap();
    assert!(Fixed::new(&small, &[0.], 0.9).is_none());
    let single = Mdp::new(0, vec![vec![vec![Branch::new(1., 0, 1.)]; 6]]).unwrap();
    assert!(Fixed::new(&single, &[0.], 0.9).is_none());
}

#[test]
fn streamed_closure_matches_repeated_relabeling_on_cyclic_graphs() {
    // A fixed stream of synthetic edge choices, independent of the simulation crate.
    let mut bits = 42u64;
    let mut index = |n: usize| {
        bits ^= bits << 13;
        bits ^= bits >> 7;
        bits ^= bits << 17;
        (bits % n as u64) as usize
    };
    for n in 2..=14 {
        for _ in 0..20 {
            let mut states: Vec<_> = (0..n).collect();
            for i in (1..n).rev() {
                states.swap(i, index(i + 1));
            }
            let mut model = Vec::new();
            for &s in &states {
                let mut edges = vec![s; 6];
                if index(3) == 0 {
                    edges[index(6)] = index(n);
                }
                model.push(edges);
            }
            let table = model
                .iter()
                .map(|row| row.iter().map(|&s| law(s, 1.)).collect())
                .collect();
            let proof = first(&Mdp::new(0, table).unwrap());
            let mut ids: Vec<_> = (0..n).collect();
            loop {
                let mut changed = false;
                for s in 0..n {
                    for t in 0..n {
                        if ids[s] == ids[t] {
                            for &to in &model[t] {
                                let a = ids[model[s][0]];
                                let b = ids[to];
                                if a != b {
                                    changed = true;
                                    for id in &mut ids {
                                        if *id == b {
                                            *id = a;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            for s in 0..n {
                for t in 0..n {
                    assert_eq!(
                        proof.classes[s].parent == proof.classes[t].parent,
                        ids[s] == ids[t]
                    );
                }
            }
        }
    }
}

#[test]
fn equality_at_the_rounded_threshold_is_insufficient() {
    let model = Mdp::new(0, vec![row(0, 1.)]).unwrap();
    let mut proof = Fixed::new(&model, &[0.], 0.9).unwrap();
    let span = (1_f64.next_up() - 1_f64.next_down()).next_up();
    let threshold = (0.9_f64.mul_add(span, proof.slack).next_up() / proof.discount).next_up();
    for (gap, expected) in [(threshold, false), (threshold.next_up(), true)] {
        proof.gaps[0] = gap;
        proof.certify(&model, &[0.], 0.9, &[1.]).unwrap();
        assert_eq!(proof.active, expected);
        assert_eq!(proof.gaps[0].is_infinite(), expected);
    }
}

#[test]
fn negative_zero_ties_and_tiny_returns_use_the_same_winner() {
    let mut actions = vec![law(0, -1.); 6];
    actions[1] = law(0, -0.);
    actions[2] = law(0, 0.);
    for edge in &mut actions[1] {
        edge.discount = 0.;
    }
    let model = Mdp::new(0, vec![actions, row(1, 2.)]).unwrap();
    assert!(first(&model).gaps[0].is_finite());
    let out = compare(&model, 0.9, 64);
    assert_eq!(out.actions[0], Some(1));
    assert_eq!(out.values[0].to_bits(), (-0_f64).to_bits());

    let subnormal = Mdp::new(0, vec![row(0, f64::from_bits(100))]).unwrap();
    for limit in [10, 11, 12, 19, 20, 21, 39, 40, 41, 79, 80, 81] {
        compare(&subnormal, 0.999, limit);
    }
}
