// A diagnostic compiled only in a private copy of the timed reader.
pub(crate) fn check_support() {
    let params: [u32; crate::plan::HEADER] = [1, 3, 2, 7, 3, 0, 0, 1, 0, 7, 7, 0, 7];
    let d = dims(&params);
    let values = [f64::MIN, -1., -0., 0., f64::from_bits(1), 1., f64::MAX];
    let modes = [
        (0, 0., 0),
        (1, 0., 0),
        (1, 0.2, 0),
        (2, 1., 0),
        (3, 0., 1),
        (3, 0., 2),
        (4, 0., 0),
    ];
    let mut calls = 0usize;
    let mut direct = 0usize;
    for compact in [false, true] {
        let layout = layout::interior(d, 0, compact);
        for actor in 0..2 {
            for chance in [false, true] {
                for mask in 0..8 {
                    let mut tree = vec![0; 9 * d.n];
                    tree[1 + 2 * d.n] = actor;
                    tree[1 + 3 * d.n] = u32::from(chance);
                    for a in 0..3 {
                        if mask & (1 << a) != 0 {
                            tree[1 + (6 + a) * d.n] = (2 + a) as u32;
                            tree[2 + a + 4 * d.n] = (1 + a) as u32;
                        }
                    }
                    for code in 0..values.len().pow(3) {
                        let mut data = vec![0.; 10 * d.n];
                        for a in 0..3 {
                            let index = code / values.len().pow(a as u32) % values.len();
                            data[payoff(layout, 2 + a, actor as usize)] = values[index];
                            data[payoff(layout, 2 + a, 1 - actor as usize)] = [-0., 1., -1.][a];
                            data[weights_start(layout, 1) + a * layout.stride] =
                                [0., 0.25, 0.75][a];
                        }
                        for (mode, param, k) in modes {
                            let mut slow = data.clone();
                            let mut fast = data.clone();
                            let (mass, none) =
                                weights(layout, &tree, &mut slow, 1, mode, param, k, true);
                            let (sum, point) =
                                weights(layout, &tree, &mut fast, 1, mode, param, k, false);
                            calls += 1;
                            assert_eq!(none, 0);
                            assert_eq!(sum.to_bits(), mass.to_bits());
                            if chance || mass <= 0. {
                                assert_eq!(point, 0);
                            }
                            if mass <= 0. {
                                continue;
                            }
                            direct += usize::from(point != 0);
                            let counted = !chance && mode == 0;
                            for p in 0..2 {
                                let reference = expected(layout, &tree, &slow, 1, p, mass, counted);
                                let mut choice = prior::ordinary(sum, counted);
                                choice.point = point;
                                let value = prior::backup(layout, &tree, &fast, 1, p, choice);
                                assert_eq!(
                                    reference.to_bits(),
                                    value.to_bits(),
                                    "mask {mask} actor {actor} code {code} mode {mode} k {k} player {p}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(direct > 0);
    println!("{calls} comparisons, {direct} direct reads");
}
