//! Shared dense tensors and loss for both training interfaces.

use super::{Device, Error, Network};
use crate::_loss::{mean_cross_entropy, mean_squared_error};
use crate::_network::{heads, matrix, row_buffer};
use burn::tensor::{Bool, Tensor, TensorData};

#[derive(Clone)]
pub(super) struct Inputs {
    observations: Tensor<2>,
    illegal: Tensor<2, Bool>,
}

#[derive(Clone)]
pub(crate) struct Batch {
    inputs: Inputs,
    policy: Tensor<2>,
    values: Tensor<2>,
    root_values: Option<(Tensor<2>, f32)>,
}

pub(crate) struct RootValues {
    pub(crate) labels: Vec<f32>,
    pub(crate) weight: f32,
}

// CPU and GPU training share validation and fixed-coordinate labels. Separate inputs follow policy inputs in the same order.
pub(crate) struct Encoded {
    pub(crate) n: usize,
    pub(crate) inputs: usize,
    pub(crate) features: Vec<f32>,
    pub(crate) illegal: Vec<bool>,
    pub(crate) probabilities: Vec<f32>,
    pub(crate) values: Vec<f32>,
    // Only a paired batch can assign loss to both sets of value outputs.
    pub(crate) root_values: Option<RootValues>,
}

impl Encoded {
    // A separate critic adds an input per row, without duplicating labels.
    pub(super) fn allocate(
        n: usize,
        separate: Option<usize>,
        inputs: usize,
        actions: usize,
        players: usize,
    ) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::EmptyBatch);
        }
        if separate.is_some_and(|count| count != n) {
            return Err(Error::Dimensions);
        }
        let observations = n
            .checked_add(separate.unwrap_or_default())
            .ok_or(Error::Dimensions)?;
        let mut illegal = row_buffer(n, actions)?;
        illegal.resize(n * actions, true);
        Ok(Self {
            n,
            inputs,
            features: row_buffer(observations, inputs)?,
            illegal,
            probabilities: row_buffer(n, actions)?,
            values: row_buffer(n, players)?,
            root_values: None,
        })
    }

    pub(crate) fn tensors(self, device: &Device) -> Batch {
        let Self {
            n,
            inputs,
            features,
            illegal,
            probabilities,
            values,
            root_values,
        } = self;
        let train = &device.clone().autodiff();
        let actions = illegal.len() / n;
        let players = values.len() / n;
        let mut batch = Inputs::new(n, inputs, features, illegal, train).with_labels(
            matrix(probabilities, actions, train),
            matrix(values, players, train),
        );
        batch.root_values =
            root_values.map(|root| (matrix(root.labels, players, train), root.weight));
        batch
    }
}

impl Inputs {
    pub(super) fn new(
        rows: usize,
        width: usize,
        features: Vec<f32>,
        illegal: Vec<bool>,
        train: &Device,
    ) -> Self {
        let actions = illegal.len() / rows;
        Self {
            observations: matrix(features, width, train),
            illegal: Tensor::from_data(TensorData::new(illegal, [rows, actions]), train),
        }
    }

    pub(super) fn with_labels(self, policy: Tensor<2>, values: Tensor<2>) -> Batch {
        Batch {
            inputs: self,
            policy,
            values,
            root_values: None,
        }
    }
}

impl Batch {
    pub fn loss(self, model: &impl Network) -> Result<Tensor<1>, Error> {
        let [n, players] = self.values.dims();
        let observations = self.inputs.observations;
        let rows = observations.dims()[0];
        let Some((labels, weight)) = self.root_values else {
            return heads::loss(
                model,
                observations,
                (self.policy, self.values),
                Some(self.inputs.illegal),
            );
        };
        // In mixed batches the critic also needs all root features.
        let (logits, values) =
            heads::predict(model, observations, self.policy.dims(), [rows, players])?;
        let root = mean_squared_error(values.clone().narrow(0, 0, n), labels);
        let policy_loss = mean_cross_entropy(logits, self.policy, self.inputs.illegal);
        let mse = mean_squared_error(values.narrow(0, n, n), self.values);
        let value_loss = root.mul_scalar(weight) + mse.mul_scalar(1. - weight);
        Ok(policy_loss + value_loss)
    }
}

#[cfg(all(feature = "cuda-graph", feature = "cube-loss", feature = "cube-adam"))]
mod replay;

#[cfg(feature = "profile-rolling")]
pub use replay::student;
