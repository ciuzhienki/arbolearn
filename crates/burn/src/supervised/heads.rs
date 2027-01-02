//! Consecutive targets share a model and an optimizer. Single objectives
//! keep the original record IDs, allocations and reduction paths.

use super::{Batch, Error, Kind, Network, Objective, Spec, Tensor, forward};
use crate::_loss::{mean_cross_entropy, mean_squared_error};
use crate::_network::heads;
use std::sync::Arc;

#[derive(Clone, PartialEq, Eq)]
pub(crate) enum Heads {
    Single(Objective),
    Columns(Arc<[(usize, Objective)]>),
}

impl Objective {
    fn code(self) -> usize {
        match self {
            Self::CrossEntropy => 1,
            Self::MeanSquaredError => 2,
        }
    }

    fn loss(self, scores: Tensor<2>, targets: Tensor<2>) -> Tensor<1> {
        match self {
            Self::CrossEntropy => mean_cross_entropy(scores, targets, None),
            Self::MeanSquaredError => mean_squared_error(scores, targets),
        }
    }
}

impl Heads {
    pub(super) fn new(width: usize, columns: &[(usize, Objective)]) -> Result<Self, Error> {
        let mut remaining = width;
        for &(n, objective) in columns {
            // A singleton softmax silently gives zero loss and zero gradient.
            if n == 0 || (n == 1 && objective == Objective::CrossEntropy) {
                return Err(Error::Dimensions);
            }
            remaining = remaining.checked_sub(n).ok_or(Error::Dimensions)?;
        }
        match columns {
            [] => Err(Error::Dimensions),
            _ if remaining != 0 => Err(Error::Dimensions),
            &[(_, objective)] => Ok(Self::Single(objective)),
            _ => Ok(Self::Columns(columns.into())),
        }
    }

    // Heads::new has already checked every width against the same network.
    pub(super) fn columns(
        &self,
        width: usize,
        index: usize,
    ) -> Result<std::ops::Range<usize>, Error> {
        match self {
            Self::Single(_) if index == 0 => Ok(0..width),
            Self::Single(_) => Err(Error::Dimensions),
            Self::Columns(heads) => {
                let (len, _) = heads.get(index).ok_or(Error::Dimensions)?;
                let start = heads.iter().take(index).map(|h| h.0).sum::<usize>();
                Ok(start..start + len)
            }
        }
    }

    pub(super) fn append_target(
        &self,
        row: &[f32],
        width: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), Error> {
        match self {
            Self::Single(head) => head.append_target(row, width, out),
            Self::Columns(heads) => {
                if row.len() != width {
                    return Err(Error::Dimensions);
                }
                let mut rest = row;
                for &(n, head) in heads.iter() {
                    let (target, next) = rest.split_at_checked(n).ok_or(Error::Dimensions)?;
                    head.append_target(target, n, out)?;
                    rest = next;
                }
                Ok(())
            }
        }
    }

    pub(super) fn loss(&self, batch: Batch, model: &impl Network) -> Result<Tensor<1>, Error> {
        let Batch { features, targets } = batch;
        let columns = match self {
            Self::Single(head) => return Ok(head.loss(forward(model, features)?, targets)),
            Self::Columns(heads) => heads.as_ref(),
        };
        // Reuse the policy and value projections for their exact dense
        // counterpart. A separate projection can avoid two reverse scatters.
        if let &[
            (n, Objective::CrossEntropy),
            (m, Objective::MeanSquaredError),
        ] = columns
        {
            let labels = (targets.clone().narrow(1, 0, n), targets.narrow(1, n, m));
            return heads::loss(model, features, labels, None);
        }
        let outputs = forward(model, features)?;
        let blocks = || {
            let mut start = 0;
            let labels = targets.clone();
            columns.iter().map(move |&(width, objective)| {
                let offset = start;
                start += width;
                (
                    objective,
                    offset,
                    width,
                    labels.clone().narrow(1, offset, width),
                )
            })
        };
        #[cfg(feature = "cpu-fast")]
        {
            use crate::_loss::{Labels, mean_columns};
            let labels = blocks().map(|(objective, _, _, y)| match objective {
                Objective::CrossEntropy => Labels::Categorical(y, None),
                Objective::MeanSquaredError => Labels::Regression(y),
            });
            if let Some(loss) = mean_columns(&outputs, labels) {
                return Ok(loss);
            }
        }
        blocks()
            .map(|(objective, start, width, t)| {
                objective.loss(outputs.clone().narrow(1, start, width), t)
            })
            .reduce(|left, right| left + right)
            .ok_or(Error::Dimensions)
    }

    pub(super) fn spec(&self, model: &impl Network, rate: f64) -> Spec {
        let code = match self {
            Self::Single(head) => head.code(),
            Self::Columns(_) => 3,
        };
        let mut spec = Spec::new(
            Kind::Supervised,
            model,
            &[("objective", code.into()), ("rate", rate.into())],
        );
        if let Self::Columns(heads) = self {
            for (i, &(width, head)) in heads.iter().enumerate() {
                spec.setting(format!("width_{i}"), width);
                spec.setting(format!("objective_{i}"), head.code());
            }
        }
        spec
    }
}
