//! The effective last layer stays differentiable until export.
use super::Result;
use arbolearn_burn::{Device, Mlp, MlpWeights, Network};
use burn::module::{Module, Param};
use burn::nn::Linear;
use burn::tensor::{Tensor, TensorData, activation::relu, module::linear};

pub trait Head: Network {
    fn initial(w: &MlpWeights, device: &Device, id: usize) -> Result<Self>;
    fn fold(&self) -> Result<MlpWeights>;
}

impl Head for Mlp {
    fn initial(w: &MlpWeights, device: &Device, id: usize) -> Result<Self> {
        assert_eq!(id, 0);
        Ok(Self::from_weights(w, device)?)
    }
    fn fold(&self) -> Result<MlpWeights> {
        Ok(self.export()?)
    }
}

#[derive(Module, Debug)]
pub struct Split {
    hidden: Linear,
    actions: Linear,
    value: Linear,
    #[module(skip)]
    center: bool,
}

fn bias(layer: &Linear) -> Tensor<1> {
    layer.bias.as_ref().expect("bias").val()
}

fn combine<const D: usize>(a: Tensor<D>, v: Tensor<D>, center: bool) -> Tensor<D> {
    let correction = if center {
        v - a.clone().mean_dim(D - 1)
    } else {
        v
    };
    a + correction
}

impl Split {
    fn effective(&self) -> (Tensor<2>, Tensor<1>) {
        let a = &self.actions;
        let v = &self.value;
        (
            combine(a.weight.val(), v.weight.val(), self.center),
            combine(bias(a), bias(v), self.center),
        )
    }

    // The synthetic comparison deliberately changes the order of rounding.
    pub fn score_first(&self, features: Tensor<2>) -> Tensor<2> {
        let x = relu(self.hidden.forward(features));
        combine(
            self.actions.forward(x.clone()),
            self.value.forward(x),
            self.center,
        )
    }
}

impl Network for Split {
    fn inputs(&self) -> usize {
        3
    }
    fn outputs(&self) -> usize {
        8
    }
    fn layout(&self) -> Vec<usize> {
        vec![32, 8, usize::from(self.center)]
    }
    fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        let x = relu(self.hidden.forward(input));
        let (w, b) = self.effective();
        linear(x, w, Some(b))
    }
}

pub fn data<const D: usize>(x: Tensor<D>) -> Vec<f32> {
    let v = x.into_data().try_into_vec::<f32>().expect("float32");
    assert!(v.iter().all(|x| x.is_finite()));
    v
}
impl Head for Split {
    fn initial(w: &MlpWeights, device: &Device, id: usize) -> Result<Self> {
        assert!(matches!(id, 1 | 2));
        let center = id == 2;
        assert_eq!(
            [w.inputs, w.hidden, w.outputs, w.data.len()],
            [3, 32, 8, 392]
        );
        let mut values = w.data.iter().map(|&x| x as f32);
        let mut take = |n| values.by_ref().take(n).collect::<Vec<_>>();
        let hidden = Linear {
            weight: Param::from_tensor(Tensor::from_data(
                TensorData::new(take(96), [3, 32]),
                device,
            )),
            bias: Some(Param::from_tensor(Tensor::from_data(
                TensorData::new(take(32), [32]),
                device,
            ))),
        };
        let aw: Tensor<2> = Tensor::from_data(TensorData::new(take(256), [32, 8]), device);
        let ab: Tensor<1> = Tensor::from_data(TensorData::new(take(8), [8]), device);
        let vw = if center {
            aw.clone().mean_dim(1)
        } else {
            Tensor::zeros([32, 1], device)
        };
        let vb = if center {
            ab.clone().mean_dim(0)
        } else {
            Tensor::zeros([1], device)
        };
        let actions = Linear {
            weight: Param::from_tensor(aw),
            bias: Some(Param::from_tensor(ab)),
        };
        let value = Linear {
            weight: Param::from_tensor(vw),
            bias: Some(Param::from_tensor(vb)),
        };
        Ok(Self {
            hidden,
            actions,
            value,
            center,
        })
    }

    fn fold(&self) -> Result<MlpWeights> {
        let m = self.valid();
        let (w, b) = m.effective();
        let values = data(m.hidden.weight.val())
            .into_iter()
            .chain(data(bias(&m.hidden)))
            .chain(data(w))
            .chain(data(b));
        Ok(MlpWeights {
            inputs: 3,
            hidden: 32,
            outputs: 8,
            data: values.map(f64::from).collect(),
        })
    }
}
