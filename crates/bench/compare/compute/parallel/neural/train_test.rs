use super::*;
use std::collections::HashSet;

fn range(a: usize, b: usize) -> i32 {
    let dx = (a % 8) as i32 - (b % 8) as i32;
    let dy = (a / 8) as i32 - (b / 8) as i32;
    let mut best = 99;
    for x in [-8, 0, 8] {
        for y in [-4, 0, 4] {
            best = best.min((dx + x).abs() + (dy + y).abs());
        }
    }
    best
}

#[test]
fn all_columns_follow_public_fares_and_geometry() {
    // Recover fares from the cost of staying after a trip of distance four.
    // The two pilot fingerprints also appear in the independent world tests.
    for (seed, fingerprint) in [
        (0, 0xc34d_5dd4_173f_a7e6),
        (u32::MAX, 0x6171_928a_2558_1ce5),
    ] {
        let x = model::features(seed);
        assert_eq!(x.len(), STATES * I);
        assert_eq!(&x[(STATES - 1) * I..], &[0.; I]);
        let fares: [[_; 32]; 8] = std::array::from_fn(|t| {
            std::array::from_fn(|a| {
                let s = t * 1024 + (a ^ 4) * 32 + a;
                let f = 16. * x[s * I] + 12.;
                assert!((0.0..=15.0).contains(&f) && f.fract() == 0.);
                f as i32
            })
        });
        let code = fares
            .iter()
            .flatten()
            .fold(0u64, |h, &v| h.wrapping_mul(257).wrapping_add(v as u64));
        assert_eq!(code, fingerprint);
        for s in 0..STATES - 1 {
            let (t, p, h) = (s >> 10, (s >> 5) & 31, s & 31);
            let mut expected = [0.; I];
            let mut local = [0; 32];
            for (a, gain) in local.iter_mut().enumerate() {
                let j = (a % 8 + 8 - h % 8) % 8 + 8 * ((a / 8 + 4 - h / 8) % 4);
                let tax = [6, 4, 2, 0, 0, 0, 0][range(p, a) as usize];
                *gain = fares[t][a] - 8 - tax - 2 * range(h, a) - i32::from(h == a) * 4;
                expected[j] = *gain as f32 / 16.;
                if t < 7 {
                    expected[32 + j] = (fares[t + 1][a] as f32 - 7.5) / 8.;
                }
            }
            local.sort_unstable_by(|a, b| b.cmp(a));
            for j in 0..8 {
                expected[64 + j] = local[j] as f32 / 8.;
                if let Some(row) = fares.get(t + j) {
                    expected[72 + j] = 1.;
                    for &v in row {
                        expected[80 + j] += (v as f32 - 7.5) / 128.;
                        expected[88 + j] += if v >= 12 { 3. / 32. } else { -1. / 32. };
                    }
                }
            }
            assert_eq!(x[s * I..(s + 1) * I], expected, "state {s}");
        }
    }
}

#[test]
fn labels_match_top_down_routes() {
    fn visit(s: usize, x: &[f32], memo: &mut [Option<i32>]) -> i32 {
        if let Some(v) = memo[s] {
            return v;
        }
        let here = s % 32;
        let t = s / 1024;
        let best = (0..32)
            .map(|j| {
                let a = (here % 8 + j % 8) % 8 + 8 * ((here / 8 + j / 8) % 4);
                let r = (x[s * I + j] * 16.) as i32;
                if t == 7 {
                    r
                } else {
                    r + visit((t + 1) * 1024 + here * 32 + a, x, memo)
                }
            })
            .max()
            .unwrap();
        memo[s] = Some(best);
        best
    }
    let x = model::features(0);
    let targets = labels(&Board::new(0));
    let mut memo = vec![None; STATES];
    for (s, &expected) in targets.iter().enumerate().take(STATES - 1) {
        assert_eq!(visit(s, &x, &mut memo), expected);
    }
    assert_eq!(targets[STATES - 1], 0);
}

#[test]
fn balanced_samples_are_distinct_and_repeatable() {
    for t in 0..8 {
        let ids = sample(0, t);
        assert_eq!(ids, sample(0, t));
        assert_eq!(ids.into_iter().collect::<HashSet<_>>().len(), PER_TURN);
        assert!(ids.iter().all(|s| s / 1024 == t));
    }
}

#[test]
fn fused_hidden_wide_head_and_sink() {
    let mut x = vec![0.; STATES * I];
    let mut m = zero();
    x[0] = 1. - f32::EPSILON;
    m.w1[0] = -1. - f32::EPSILON;
    m.b1[0] = 1.;
    m.w2[0] = (1u64 << 46) as f32;
    m.b1[1] = -1.;
    m.w2[1] = 17.;
    m.b2 = -0.25;
    assert_eq!(m.value(&x, 0), 0.75);
    assert_eq!(m.value(&x, STATES - 1), 0.);
    let mut m = zero();
    m.b1[..3].fill(1.);
    m.w2[..3].copy_from_slice(&[16_777_216., 1., -16_777_216.]);
    assert_eq!(predict(&m, &x[..I]), 1.);
}

#[test]
fn analytic_gradient_and_optimizer_state() {
    let mut model = zero();
    let mut g = zero();
    let mut e = Example {
        x: [0.; I],
        y: -0.5,
    };
    e.x[3] = 0.5;
    model.w1[3 * H + 2] = 0.5;
    model.b1[2] = 0.25;
    model.w2[2] = 1.5;
    model.w2[0] = 1.;
    model.b2 = -0.25;
    for _ in 0..BATCH {
        assert_eq!(accumulate(&model, &mut g, &e), 1.);
    }
    assert_eq!(
        (g.b1[0], g.b1[2], g.w1[3 * H + 2], g.w2[2], g.b2),
        (0., 192., 96., 64., 128.)
    );
    let mut opt = Adam::new();
    opt.step(&mut model, &mut g, 0.002);
    assert!((model.b2 + 0.252).abs() < 1e-7);
    assert!(params(&mut g).all(|v| *v == 0.));
    let after = model.b2;
    opt.step(&mut model, &mut g, 0.002);
    assert!(model.b2 < after);
    assert_eq!(model.w2[0], 1.);
}

#[test]
fn little_endian_round_trip_and_rejections() {
    let file = std::env::temp_dir().join(format!("stations-test-{}.f32", std::process::id()));
    let m = initial();
    let p = m.packed();
    assert_eq!(p.len(), PARAMETERS);
    assert_eq!(&p[..I * H], m.w1);
    assert_eq!(&p[I * H..(I + 1) * H], m.b1);
    assert_eq!(&p[(I + 1) * H..PARAMETERS - 1], m.w2);
    assert_eq!(p[PARAMETERS - 1], m.b2);
    save(&m, &file).unwrap();
    assert!(save(&m, &file).is_err());
    let mut bytes = fs::read(&file).unwrap();
    assert_eq!(bytes[..4], m.w1[0].to_le_bytes());
    bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(&file, &bytes).unwrap();
    assert!(Model::read(&file).is_err());
    fs::write(&file, &bytes[..4]).unwrap();
    assert!(Model::read(&file).is_err());
    fs::remove_file(file).unwrap();
}
