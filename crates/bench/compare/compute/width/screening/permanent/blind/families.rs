// Append to the first six applications and their common trial helpers.

const GAMMA: f64 = 15. / 16.;

fn vent(mut draw: Draw) -> (Rows, Solve) {
    let mut rows = Vec::with_capacity(32);
    for h in 0..4 {
        let fixed = [24, 144, 88, 40][h];
        let gain = [0, 3, 1, 0][h] + draw.below(2) as i32;
        let price = 3 + draw.below(8) as i32;
        let down = (1 + draw.below(3)) as f64 / 8.;
        let up = (1 + draw.below(3)) as f64 / 8.;
        for heat in 0..8 {
            let mut row = Vec::with_capacity(6);
            for fan in 0..6 {
                let center = heat + gain - fan;
                let mut law = Vec::with_capacity(3);
                for (shock, p) in [(-1, down), (0, 1. - down - up), (1, up)] {
                    let k = (center + shock).clamp(0, 7);
                    let ticks = fixed + price * fan + 4 * (k - 3).pow(2);
                    let next = 8 * ((h + 1) % 4) + k as usize;
                    law.push(Branch::new(p, next, -(ticks as f64) / 32.));
                }
                row.push(law);
            }
            rows.push(row);
        }
    }
    (
        rows,
        Solve {
            gamma: GAMMA,
            tolerance: 2_f64.powi(-30),
            limit: 448,
        },
    )
}

fn lease(seed: u64) -> (Rows, Solve) {
    let mut draw = Draw(seed);
    let mut rows = vec![vec![vec![]; 6]; 41];
    rows[0][0] = (1..=32)
        .map(|i| Branch::new(1. / 32., i, -1. / 8.))
        .collect();
    let mut scales = [0.; 4];
    for (sector, scale) in scales.iter_mut().enumerate() {
        let low = 3. + draw.below(8) as f64 / 8.;
        *scale = 1. + draw.below(8) as f64 / 8.;
        let high = low + (1. + GAMMA) * *scale;
        let index = 33 + 2 * sector;
        rows[index][0].push(Branch::new(1., index + 1, high));
        rows[index + 1][0].push(Branch::new(1., index, low));
    }
    for i in 0..32 {
        let sector = i % 4;
        let index = 33 + 2 * sector;
        let fee = (1 + draw.below(16)) as f64 / 64.;
        let rotation = draw.below(6);
        for a in 0..6 {
            let p = (1 + (a + rotation) % 6) as f64 / 8.;
            let cost = fee + GAMMA * p * scales[sector];
            rows[1 + i][a] = vec![
                Branch::new(p, index, -cost),
                Branch::new(1. - p, index + 1, -cost),
            ];
        }
    }
    (
        rows,
        Solve {
            gamma: GAMMA,
            tolerance: 0.,
            limit: 127 + (seed % 2) as usize,
        },
    )
}

fn order(seed: u64) -> Vec<&'static str> {
    let mut cases = vec![
        "radio", "route", "margin", "locate", "three", "edge", "vent", "lease",
    ];
    let mut rank = (seed % 40320) as usize;
    [5040, 720, 120, 24, 6, 2, 1, 1]
        .into_iter()
        .map(|n| {
            let i = rank / n;
            rank %= n;
            cases.remove(i)
        })
        .collect()
}

fn checked_oracle(pair: &Pair, solve: Solve) -> Solution {
    let answer = oracle(&pair.model, solve).unwrap();
    for arm in *b"ABCDE" {
        pair.checked(arm, solve, &answer);
    }
    answer
}

// Check the horizons around possible inspection depths without timing them.
fn pressure(seed: u64) {
    let (rows, solve) = lease(seed);
    let pair = Pair::new(rows);
    for limit in [
        10, 11, 12, 19, 20, 21, 39, 40, 41, 79, 80, 81, 126, 127, 128,
    ] {
        let answer = checked_oracle(&pair, Solve { limit, ..solve });
        assert_eq!(answer.sweeps, limit);
        let p = if limit % 2 == 0 { 1. / 8. } else { 6. / 8. };
        for i in 1..=32 {
            let a = answer.actions[i].unwrap();
            assert_eq!(pair.model.outcomes(i, a).unwrap()[0].probability, p);
        }
    }

    let law = |start, reward, discount| {
        [(start, 0.25), (start + 1, 0.75)]
            .map(|(next, probability)| Branch {
                probability,
                next,
                reward,
                discount,
            })
            .to_vec()
    };
    // At input t the second action pays 2^(-t) - 2^(-14).
    let mut first = vec![law(1, -8., 1.); 6];
    first[0] = law(1, -0., 0.);
    first[1] = law(1, 1. - 2_f64.powi(-14), 1.);
    let mut drift = vec![law(1, -8., 1.); 6];
    drift[0] = law(1, -1., 1.);
    let tie = Pair::new(vec![first, drift.clone(), drift]);
    for limit in 13..=15 {
        let result = checked_oracle(
            &tie,
            Solve {
                gamma: 0.5,
                tolerance: 0.,
                limit,
            },
        );
        assert_eq!(result.sweeps, limit);
        assert_eq!(result.actions[0], Some(usize::from(limit < 14)));
        if limit == 15 {
            assert_eq!(result.values[0].to_bits(), (-0_f64).to_bits());
        }
    }

    // The winning value has magnitude MAX * (1 - gamma^t) up to rounding.
    // A losing score exceeds MAX at t = 12 while the winner is still finite.
    let mut row = vec![law(0, -f64::MAX / 2., 1.); 6];
    row[0] = law(0, -f64::MAX / 16., 1.);
    let bad = Pair::new(vec![row.clone(), row]);
    let before = checked_oracle(&bad, Solve { limit: 11, ..solve });
    assert_eq!(before.actions, [Some(0), Some(0)]);
    let check = Solve { limit: 12, ..solve };
    assert_eq!(oracle(&bad.model, check).unwrap_err(), Error::NonFinite);
    bad.reject(
        GAMMA,
        0.,
        check.limit,
        Error::NonFinite,
        old::Error::NonFinite,
    );
}
