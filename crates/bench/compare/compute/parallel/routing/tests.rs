use super::*;

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 2e-12 * (1. + b.abs()), "{a} vs {b}");
}

fn subsets(values: &[f64], rate: f64) -> f64 {
    let mut total = 0.;
    for mask in 0..1usize << values.len() {
        let mut factor = 1.;
        let mut remaining = values.len();
        for (i, &x) in values.iter().enumerate() {
            if mask & (1 << i) != 0 {
                factor *= rate * x / remaining as f64;
                remaining -= 1;
            }
        }
        total += factor;
    }
    total * (-rate / 2.).exp()
}

#[test]
fn fixed_products_and_series_do_not_need_the_reward_law() {
    for row in [
        [0.; 6],
        [1.; 6],
        [0.21; 6],
        [0., 0., 1., 0., 1., 1.],
        [0., 1., 0.5, 0.2, 0., 0.76],
    ] {
        for rate in [1., 2., 8.] {
            let [mean, fixed, series] = controls(&row, rate);
            close(series, subsets(&row, rate));
            let mut other = row;
            other.reverse();
            close(fixed, product(&other, rate, other.len()));
            close(
                mean,
                (rate / 6. * row.iter().map(|x| x - 0.5).sum::<f64>()).exp(),
            );
        }
    }
}

#[test]
fn zero_returns_and_zero_count_are_different() {
    assert_eq!(product(&[], 2., 2), 1.);
    assert_eq!(product(&[0., 0.], 2., 2), 0.25);
    assert_eq!(product(&[1., 1.], 2., 2), 2.25);
    assert_eq!(assignment(3, [2, 1, 2].into_iter()), [0, 1, 2]);
}

#[test]
#[should_panic]
fn product_rejects_out_of_range_data() {
    product(&[1., 1.1], 2., 2);
}

#[test]
#[should_panic]
fn product_rejects_zero_factor_at_lower_endpoint() {
    product(&[0.], 4., 2);
}

#[test]
fn one_label_has_the_same_score_under_every_rule() {
    for law in LAWS {
        let row = evaluate(law, 16, 32, &Draws::new(9, 31, 7));
        for s in row.values {
            assert_eq!(s[0], row.values[0][0]);
            assert_eq!(s[1], 1.);
        }
        assert_eq!((row.extra, row.single, row.empty), (0, 0, 0));
        assert_eq!(row.values[1], row.values[4]);
    }
}

#[test]
fn translation_can_move_the_packet_but_not_the_ideal_policy() {
    let chance = |reward: f64| {
        let a = product(&[reward; 4], 2., 2);
        a / (a + product(&[], 2., 2))
    };
    assert_eq!(chance(0.5), 0.5);
    close(chance(1.), 81. / 97.);
    for reward in [0.5, 1.] {
        let fixed = product(&[reward; 2], 2., 2);
        assert_eq!(fixed / (fixed + fixed), 0.5);
    }
}

#[test]
#[should_panic]
fn reject_nan() {
    product(&[f64::NAN], 2., 2);
}

#[test]
fn largest_panel_has_disjoint_sources() {
    let draws = Draws::new(5, 59, 4095);
    let count = assignment(1024, (0..2048).map(|i| draws.route(i, 1024)));
    assert_eq!(count.iter().sum::<usize>(), 2048);
    assert_ne!(draws.noise(1023, 2047), draws.proposal(0));
    let record = evaluate(Law::Noise, 2, 2048, &draws);
    assert_eq!(
        record.empty as usize,
        count.iter().filter(|&&v| v == 0).count()
    );
    assert_eq!(record.single as usize, 2048 - count[0].max(2));
}

#[test]
fn ordered_slots_recover_all_weights_and_work() {
    for (i, law) in LAWS.into_iter().enumerate() {
        for trial in 0..16 {
            let rng = Draws::new(71, i, trial);
            let row = evaluate(law, 2, 32, &rng);
            let mut count = [0; 16];
            let mut weights = [[1.; 16]; 4];
            let mut scores = [0.; 16];
            // Visit slots in the random order instead of grouping counts first.
            for t in 0..32 {
                let j = rng.route(t, 16);
                let r = law.outcome(rng.proposal(j), rng.noise(j, count[j]));
                weights[0][j] *= r + 0.5;
                count[j] += 1;
            }
            let mut work = 0;
            for j in 0..16 {
                let x = rng.proposal(j);
                scores[j] = law.score(x);
                let a = law.outcome(x, rng.noise(j, 0));
                let b = law.outcome(x, rng.noise(j, 1));
                weights[1][j] = (a + b - 1.).exp();
                weights[2][j] = (a + 0.5) * (b + 0.5);
                weights[3][j] = subsets(&[a, b], 2.);
                work += count[j].max(2);
            }
            for (v, w) in row.values.iter().zip(weights) {
                let z = w.iter().sum::<f64>();
                close(v[0], w.iter().zip(scores).map(|(w, x)| w * x / z).sum());
                close(v[1], z * z / w.iter().map(|x| x * x).sum::<f64>());
                close(v[2], z / 16.);
            }
            assert_eq!(row.single as usize, 32 - count[0].max(2));
            assert_eq!(row.extra as usize, work - 32);
            assert_eq!(
                row.empty as usize,
                count.iter().filter(|&&v| v == 0).count()
            );
            close(row.values[4][0], scores[0]);
            let total = (0..32)
                .map(|j| law.outcome(rng.proposal(0), rng.noise(0, j)))
                .sum::<f64>();
            close(row.values[4][2], (total / 16. - 1.).exp());
            let mut bytes = Vec::new();
            row.write(&mut bytes).unwrap();
            assert_eq!(bytes.len(), 127);
        }
    }
}
