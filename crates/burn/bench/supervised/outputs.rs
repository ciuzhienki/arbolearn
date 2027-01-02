//! Compare caller-owned rows and a single dense buffer on the same warmed predictor.

use super::{Mlp, Result, Spec, Supervised, default_device, host, rows};

#[test]
fn prediction_storage() -> Result<()> {
    let device = default_device();
    let spec = Spec {
        objective: "joint".into(),
        seed: 41,
        shape: [512, 32, 128, 8],
        rate: 0.004,
        group: false,
    };
    let [n, d, h, c] = spec.shape;
    let model = Mlp::new(d, h, c, &device, spec.seed)?;
    let snapshot = Supervised::with_heads(model, &device, &spec.heads()?, spec.rate)?.predictor();
    let inputs = rows(&spec, spec.seed ^ 0x5445_5354, n)
        .into_iter()
        .map(|r| r.0)
        .collect::<Vec<_>>();
    let sizes = [1, 17, 128, n];
    let mut data = Vec::new();
    for size in sizes {
        let rows = inputs.get(..size).ok_or("short input")?;
        let expected = snapshot.predict(rows)?;
        let compact = snapshot.predict_batch(rows)?;
        assert_eq!(expected.len(), size);
        assert!(compact.iter().eq(expected.iter().map(Vec::as_slice)));
        data.push((rows, expected));
    }
    let sampler = std::env::var_os("MCTS_BENCH_PROFILE")
        .map(|_| host::Sampler::start())
        .transpose()?;
    let mut step = 0;
    for (rows, expected) in &data {
        // Cross the order so both interfaces see the other one first.
        for dense in [true, false, false, true] {
            step += 1;
            if dense {
                let result = snapshot.predict_batch(*rows)?;
                if let Some(s) = &sampler {
                    s.sample(step);
                }
                assert!(result.iter().eq(expected.iter().map(Vec::as_slice)));
            } else {
                let result = snapshot.predict(rows)?;
                if let Some(s) = &sampler {
                    s.sample(step);
                }
                assert_eq!(&result, expected);
            }
        }
    }
    Ok(())
}
