//! CUDA diagnostic for action ties when changing the projection batch size.
use super::*;

// Compare the projections directly. No replay, optimizer or timing in this probe.
#[test]
#[ignore = "prints joint and separate CUDA forward and backward diagnostics"]
fn joint_rows_tie_probe() -> Result<(), Error> {
    use arbolearn::rng::Rng;
    use burn::tensor::TensorData;
    use serde::Serialize;

    #[derive(Default, Serialize)]
    struct Bin {
        rows: usize,
        flips: usize,
        max_abs: f32,
        max_flipped_gap: f32,
    }

    #[derive(Default, Serialize)]
    struct Scores {
        tied: Bin,
        within_4_ulp: Bin,
        near: Bin,
        separated: Bin,
    }

    // First legal maximum in column order. Preserve equal runners-up.
    fn top(row: &[f32]) -> (usize, f32, f32) {
        let (mut action, mut best, mut second) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (i, &score) in row.iter().enumerate() {
            if score > best {
                (action, best, second) = (i, score, best);
            } else {
                second = second.max(score);
            }
        }
        (action, best, second)
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0., f32::max)
    }

    fn compare(separate: Tensor<2>, joint: Tensor<2>) -> Result<Scores, Error> {
        let [rows, width] = separate.dims();
        assert_eq!(joint.dims(), [rows, width]);
        assert!(rows > 0 && width >= 2);
        let a = read(separate)?;
        let b = read(joint)?;
        assert_eq!((a.len(), b.len()), (rows * width, rows * width));
        // Consecutive signed ranks across zero, treating -0 and +0 equally.
        let rank = |x: f32| {
            let magnitude = x.abs().to_bits() as i32;
            if x.is_sign_negative() {
                -magnitude
            } else {
                magnitude
            }
        };
        let mut scores = Scores::default();
        for (x, y) in a.chunks_exact(width).zip(b.chunks_exact(width)) {
            let (winner, best, second) = top(x);
            let gap = best - second;
            // Use only the separate reference to assign bins. The scaled
            // near bin also catches cancellation close to zero.
            let bin = if best == second {
                &mut scores.tied
            } else if rank(best).abs_diff(rank(second)) <= 4 {
                &mut scores.within_4_ulp
            } else if gap <= 32. * f32::EPSILON * best.abs().max(second.abs()).max(1.) {
                &mut scores.near
            } else {
                &mut scores.separated
            };
            bin.rows += 1;
            bin.max_abs = bin.max_abs.max(max_abs(x, y));
            if winner != top(y).0 {
                bin.flips += 1;
                bin.max_flipped_gap = bin.max_flipped_gap.max(gap);
            }
        }
        Ok(scores)
    }

    // Hold the upstream derivatives fixed to isolate the projection adjoint.
    fn backward(net: &Mlp, scores: Tensor<2>, dy: Tensor<2>) -> Result<Vec<Vec<f32>>, Error> {
        let grads = (scores * dy).sum().backward();
        let mut out = Vec::new();
        for layer in [&net.hidden, &net.output] {
            let bias = layer.bias.as_ref().ok_or(Error::Dimensions)?;
            out.push(read(
                layer.weight.val().grad(&grads).ok_or(Error::NoGradient)?,
            )?);
            out.push(read(bias.val().grad(&grads).ok_or(Error::NoGradient)?)?);
        }
        Ok(out)
    }

    let d = Device::cuda(0);
    assert!(eager_cuda(&d), "joint_rows_tie_probe needs eager CUDA");
    let shapes = [
        (16, 7, 4),
        (16, 31, 4),
        (48, 95, 4),
        (13, 64, 3),
        (33, 128, 8),
    ];
    let batches = [
        (1, 1),
        (17, 1),
        (17, 16),
        (17, 17),
        (63, 1),
        (63, 31),
        (63, 62),
        (63, 63),
        (64, 64),
        (255, 253),
    ];
    for seed in [41, 76210] {
        for (inputs, hidden, outputs) in shapes {
            let initial = Mlp::new(inputs, hidden, outputs, &d, seed)?.export()?;
            for (head, ulps) in [
                ("random", None),
                ("same", Some(0)),
                ("ulp1", Some(1)),
                ("ulp4", Some(4)),
            ] {
                let mut weights = initial.clone();
                if let Some(steps) = ulps {
                    // Copy column zero, then perturb each copied coefficient
                    // independently. The actual score gap is measured above.
                    let mut rng = Rng::new(seed + 1);
                    let output = weights
                        .data
                        .get_mut((inputs + 1) * hidden..)
                        .ok_or(Error::Dimensions)?;
                    for row in output.chunks_exact_mut(outputs).take(hidden) {
                        let (first, others) = row.split_first_mut().ok_or(Error::Dimensions)?;
                        for w in others {
                            let up = rng.open01() < 0.5;
                            let mut x = *first as f32;
                            for _ in 0..steps {
                                x = if up { x.next_up() } else { x.next_down() };
                            }
                            *w = f64::from(x);
                        }
                    }
                }
                let plain = Mlp::from_weights(&weights, &d)?;
                let separate = train(plain.clone(), &d)?;
                let shared = train(plain.clone(), &d)?;
                for (n, m) in batches {
                    // Keep the common rows identical across batch sizes and heads.
                    let sample = |offset: u64, rows: usize, cols: usize| {
                        let mut rng = Rng::new(seed + offset);
                        let data = (0..rows * cols)
                            .map(|_| (2. * rng.open01() - 1.) as f32)
                            .collect::<Vec<_>>();
                        Tensor::<2>::from_data(TensorData::new(data, [rows, cols]), &d)
                    };
                    let current = sample(2, n, inputs);
                    let next = sample(3, m, inputs);
                    let all = Tensor::<2>::cat(vec![current.clone(), next.clone()], 0);
                    let expected = separate.forward(current.autodiff());
                    let aux = plain.forward(next);
                    let (scores, selector) = shared.forward_prefix(&all, n).ok_or(Error::Output)?;
                    assert!(scores.is_tracked() && !selector.is_autodiff());
                    let training = compare(expected.clone().inner(), scores.clone().inner())?;
                    let successor = compare(aux, selector)?;
                    let dy = sample(4, n, outputs).autodiff();
                    let a = backward(&separate, expected, dy.clone())?;
                    let b = backward(&shared, scores, dy)?;
                    let gradient: Vec<_> = a.iter().zip(&b).map(|(x, y)| max_abs(x, y)).collect();
                    assert_eq!(gradient.len(), 4);
                    let record = serde_json::json!({
                        "seed": seed, "head": head, "model": [inputs, hidden, outputs],
                        "train_rows": n, "aux_rows": m, "training": training, "successor": successor,
                        "gradient_max_abs": gradient,
                        "gradient_order": ["hidden_weight", "hidden_bias", "output_weight", "output_bias"]
                    });
                    println!("joint_rows_probe {record}");
                }
            }
        }
    }
    Ok(())
}
