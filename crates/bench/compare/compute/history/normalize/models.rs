//! The dense matrices and biases come from the public Mlp initializer.
use super::Result;
use arbolearn_burn::{Device, Mlp, MlpWeights, Network};
use burn::module::{Module, Param};
use burn::nn::{LayerNorm, LayerNormConfig, Linear};
use burn::tensor::{Tensor, TensorData, activation::relu};

pub trait Model: Network {
    fn fresh(w: &MlpWeights, device: &Device) -> Result<Self>;
    fn weights(&self) -> Result<Vec<f32>>;
}

impl Model for Mlp {
    fn fresh(w: &MlpWeights, device: &Device) -> Result<Self> {
        Ok(Self::from_weights(w, device)?)
    }

    fn weights(&self) -> Result<Vec<f32>> {
        Ok(self.export()?.data.into_iter().map(|v| v as f32).collect())
    }
}

#[derive(Debug, Module)]
pub struct Normalized {
    hidden: Linear,
    norm: LayerNorm,
    output: Linear,
}

impl Network for Normalized {
    fn inputs(&self) -> usize {
        3
    }
    fn outputs(&self) -> usize {
        3
    }

    fn layout(&self) -> Vec<usize> {
        // Hidden width and the exact numerator and denominator of epsilon.
        vec![32, 1, 100_000]
    }

    fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        self.output
            .forward(relu(self.norm.forward(self.hidden.forward(input))))
    }
}

fn read<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    let v = t.into_data().try_into_vec::<f32>().expect("f32 parameter");
    assert!(v.iter().all(|x| x.is_finite()));
    v
}

impl Model for Normalized {
    fn fresh(w: &MlpWeights, device: &Device) -> Result<Self> {
        assert_eq!(
            [w.inputs, w.hidden, w.outputs, w.data.len()],
            [3, 32, 3, 227]
        );
        let mut parameters = w.data.iter().map(|&v| v as f32);
        let mut layer = |from: usize, to: usize| {
            let mut take = |n: usize| parameters.by_ref().take(n).collect::<Vec<_>>();
            Linear {
                weight: Param::from_tensor(Tensor::from_data(
                    TensorData::new(take(from * to), [from, to]),
                    device,
                )),
                bias: Some(Param::from_tensor(Tensor::from_data(
                    TensorData::new(take(to), [to]),
                    device,
                ))),
            }
        };
        let hidden = layer(3, 32);
        let output = layer(32, 3);
        let norm = LayerNormConfig::new(32).with_epsilon(1e-5).init(device);
        Ok(Self {
            hidden,
            norm,
            output,
        })
    }

    fn weights(&self) -> Result<Vec<f32>> {
        let m = self.valid();
        let mut w = Vec::with_capacity(291);
        for layer in [m.hidden, m.output] {
            w.extend(read(layer.weight.val()));
            w.extend(read(layer.bias.expect("dense offset").val()));
        }
        w.extend(read(m.norm.gamma.val()));
        w.extend(read(m.norm.beta.expect("normalization offset").val()));
        Ok(w)
    }
}

// Synthetic checks only. Measure actual forward rows separately from the
// panel's accounting based on public copy reports and transaction boundaries.
#[derive(Debug, Module)]
struct CountRows {
    net: Normalized,
    #[module(skip)]
    rows: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Network for CountRows {
    fn inputs(&self) -> usize {
        3
    }
    fn outputs(&self) -> usize {
        3
    }
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        self.rows
            .fetch_add(x.dims()[0], std::sync::atomic::Ordering::Relaxed);
        self.net.forward(x)
    }
}

pub fn check(w: &MlpWeights, device: &Device, tape: &super::Tape) -> Result<()> {
    use super::{Dqn, RootRule, Rule, config};
    use std::sync::atomic::Ordering;
    let n = Normalized::fresh(w, device)?.valid();
    let m = Mlp::from_weights(w, device)?.valid();
    let x = Tensor::from_data([[1., 2., 3.], [-2., 0., 4.], [0., -1., 2.]], device);
    let without_norm = n.output.forward(relu(n.hidden.forward(x.clone())));
    assert_eq!(
        read(m.forward(x))
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        super::bits(&read(without_norm))
    );
    let mut plain = Dqn::new(Mlp::from_weights(w, device)?, device, config(1))?;
    let mut normalized = Dqn::new(Normalized::fresh(w, device)?, device, config(1))?;
    assert!(plain.restore(&normalized.checkpoint()?).is_err());
    assert!(normalized.restore(&plain.checkpoint()?).is_err());
    for (id, rule) in [
        (0, Rule::Dqn),
        (0, Rule::Double),
        (2, Rule::Dqn),
        (4, Rule::Double),
        (6, Rule::Double),
    ] {
        let mut cfg = config(id);
        cfg.rule = rule;
        let counted = CountRows {
            net: Normalized::fresh(w, device)?,
            rows: Default::default(),
        };
        let rows = counted.rows.clone();
        let mut agent = Dqn::new(counted, device, cfg)?;
        for range in [0..14, 14..115] {
            let group = tape.batches[range.clone()]
                .iter()
                .map(|batch| {
                    let refs: Vec<_> = batch.iter().collect();
                    agent.prepare_with_rule(&refs, RootRule::Argmax)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let before = rows.load(Ordering::Relaxed);
            agent.fit_prepared(&group)?;
            let extra = range
                .clone()
                .filter(|&t| {
                    rule == Rule::Double
                        && (t == range.start || !(t as u64).is_multiple_of(cfg.sync_every))
                })
                .count();
            assert_eq!(
                rows.load(Ordering::Relaxed) - before,
                50 * range.len() + 20 * extra
            );
        }
        let trained = agent.model().net.weights()?;
        assert_ne!(trained[227..259], [1.; 32]);
        assert_ne!(trained[259..], [0.; 32]);
    }
    Ok(())
}
