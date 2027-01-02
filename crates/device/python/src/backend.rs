//! Dispatch once per Python call. Rust specializes the tree and model code for each type.

use super::{Batch, Matrix, forest::NativeForest, targets::NativeRootBatch};
use arbolearn_device::{
    Columns, Config, Dynamics, Error, F32Table, Outcome, Recurrent, Root, Table, TreePrecision,
    nn::Affine,
};

#[derive(Clone, Copy)]
pub(super) enum Actor<'a> {
    Priors(&'a [f64]),
    Logits(&'a [f64]),
}

// CPU and CUDA tables of either precision share these inherent methods.
macro_rules! updated {
    ($table:expr, $values:expr, $actor:expr) => {
        match $actor {
            None => $table.with_values($values)?,
            Some(Actor::Priors(p)) => $table.with_predictions($values, p)?,
            Some(Actor::Logits(x)) => $table.with_logits($values, x)?,
        }
    };
}

pub(super) trait Engine: Send + Sync {
    fn is_cuda(&self) -> bool {
        false
    }

    fn to_f32(&self, _compensated: bool) -> Result<Box<dyn Engine>, Error> {
        Err(Error::Config)
    }

    fn update(&self, _values: &[f64], _actor: Option<Actor<'_>>) -> Result<Box<dyn Engine>, Error> {
        Err(Error::Dimensions)
    }

    fn search(&self, batch: Batch<'_>) -> Result<Vec<Outcome>, Error>;
    fn actions(&self, batch: Batch<'_>) -> Result<Vec<i64>, Error>;
    fn columns(&self, batch: Batch<'_>) -> Result<Columns, Error>;
    fn forest(&self, roots: &[Root], config: Config) -> Result<NativeForest, Error>;

    fn roots(&self, batch: Batch<'_>, player: usize) -> Result<NativeRootBatch, Error> {
        NativeRootBatch::from_search(self.columns(batch)?, player)
    }
}

// Tables and recurrent models expose the same typed methods. Keep root
// validation, bounded dispatch and snapshot ownership in sync for f32/f64.
macro_rules! cpu_search {
    () => {
        fn search(&self, batch: Batch<'_>) -> Result<Vec<Outcome>, Error> {
            let (roots, config) = batch.cpu()?;
            self.0.search_parallel(roots, config, self.1)
        }

        fn actions(&self, batch: Batch<'_>) -> Result<Vec<i64>, Error> {
            let (roots, config) = batch.cpu()?;
            self.0.search_actions(roots, config, self.1)
        }

        fn columns(&self, batch: Batch<'_>) -> Result<Columns, Error> {
            let (roots, config) = batch.cpu()?;
            self.0.search_columns(roots, config, self.1)
        }

        fn forest(&self, roots: &[Root], config: Config) -> Result<NativeForest, Error> {
            let forest = self.0.search_forest(roots, config, self.1)?;
            Ok(NativeForest::cpu(forest, self.1))
        }
    };
}

#[cfg(feature = "cuda")]
macro_rules! device_search {
    () => {
        fn is_cuda(&self) -> bool {
            true
        }

        fn search(&self, batch: Batch<'_>) -> Result<Vec<Outcome>, Error> {
            self.search_bounded(batch.roots, batch.config, batch.limit.unwrap_or(usize::MAX))
        }

        fn actions(&self, batch: Batch<'_>) -> Result<Vec<i64>, Error> {
            self.search_actions_bounded(
                batch.roots,
                batch.config,
                batch.limit.unwrap_or(usize::MAX),
            )
        }

        fn columns(&self, batch: Batch<'_>) -> Result<Columns, Error> {
            self.search_columns_bounded(
                batch.roots,
                batch.config,
                batch.limit.unwrap_or(usize::MAX),
            )
        }

        fn forest(&self, roots: &[Root], config: Config) -> Result<NativeForest, Error> {
            self.search_forest(roots, config).map(NativeForest::cuda)
        }

        fn roots(&self, batch: Batch<'_>, player: usize) -> Result<NativeRootBatch, Error> {
            let batch = self.search_roots_bounded(
                batch.roots,
                batch.config,
                batch.limit.unwrap_or(usize::MAX),
                player,
            )?;
            Ok(NativeRootBatch::cuda(batch, true))
        }
    };
}

impl Engine for (Table, usize) {
    fn to_f32(&self, compensated: bool) -> Result<Box<dyn Engine>, Error> {
        let mut table = self.0.to_f32()?;
        if compensated {
            table = table.with_compensated_backups();
        }
        Ok(Box::new((table, self.1)))
    }

    fn update(&self, values: &[f64], actor: Option<Actor<'_>>) -> Result<Box<dyn Engine>, Error> {
        Ok(Box::new((updated!(self.0, values, actor), self.1)))
    }

    cpu_search!();
}

impl Engine for (F32Table, usize) {
    fn update(&self, values: &[f64], actor: Option<Actor<'_>>) -> Result<Box<dyn Engine>, Error> {
        Ok(Box::new((updated!(self.0, values, actor), self.1)))
    }

    cpu_search!();
}

#[cfg(feature = "cuda")]
impl Engine for arbolearn_device::cuda::CudaTable<'_, f32> {
    fn update(&self, values: &[f64], actor: Option<Actor<'_>>) -> Result<Box<dyn Engine>, Error> {
        Ok(Box::new(updated!(self, values, actor)))
    }

    device_search!();
}

impl<M: Dynamics> Engine for (Recurrent<M>, usize) {
    cpu_search!();
}

impl<M: Dynamics> Engine for (Recurrent<M, f32>, usize) {
    cpu_search!();
}

#[cfg(feature = "cuda")]
impl Engine for arbolearn_device::cuda::CudaTable<'_> {
    fn to_f32(&self, compensated: bool) -> Result<Box<dyn Engine>, Error> {
        let mut table = self.to_f32()?;
        if compensated {
            table = table.with_compensated_backups();
        }
        Ok(Box::new(table))
    }

    fn update(&self, values: &[f64], actor: Option<Actor<'_>>) -> Result<Box<dyn Engine>, Error> {
        Ok(Box::new(updated!(self, values, actor)))
    }

    device_search!();
}

#[cfg(feature = "cuda")]
impl<M: Dynamics> Engine for arbolearn_device::cuda::CudaModel<'_, M> {
    device_search!();
}

#[cfg(feature = "cuda")]
impl<M: Dynamics> Engine for arbolearn_device::cuda::CudaModel<'_, M, f32> {
    device_search!();
}

pub(super) fn precision(name: &str) -> pyo3::PyResult<TreePrecision> {
    match name {
        "f64" => Ok(TreePrecision::F64),
        "f32" => Ok(TreePrecision::F32),
        "f32-compensated" => Ok(TreePrecision::F32Compensated),
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "expected tree_precision to be f64, f32 or f32-compensated",
        )),
    }
}

pub(super) fn host_model<M: Dynamics>(
    model: Recurrent<M>,
    workers: usize,
    precision: TreePrecision,
) -> Result<Box<dyn Engine>, Error> {
    if precision == TreePrecision::F64 {
        return Ok(Box::new((model, workers)));
    }
    let mut single = model.into_f32()?;
    if precision == TreePrecision::F32Compensated {
        single = single.with_compensated_backups();
    }
    Ok(Box::new((single, workers)))
}

pub(super) fn affine_model(
    model: Recurrent<Affine>,
    workers: usize,
    cuda: Option<usize>,
    precision: TreePrecision,
    warp: bool,
) -> Result<Box<dyn Engine>, Error> {
    #[cfg(feature = "cuda")]
    if let Some(device) = cuda {
        if precision == TreePrecision::F64 {
            let gpu = model.into_cuda(device);
            return Ok(Box::new(if warp { gpu.with_warp_dynamics() } else { gpu }));
        }
        let mut single = model.into_f32()?;
        if precision == TreePrecision::F32Compensated {
            single = single.with_compensated_backups();
        }
        let gpu = single.into_cuda(device);
        return Ok(Box::new(if warp { gpu.with_warp_dynamics() } else { gpu }));
    }
    if warp || cuda.is_some() {
        return Err(Error::Config);
    }
    host_model(model, workers, precision)
}

pub(super) fn affine(
    states: Matrix,
    transitions: Vec<Matrix>,
    discounts: Vec<f64>,
    head: Option<Matrix>,
) -> Result<Recurrent<Affine>, Error> {
    let rows = states.first().ok_or(Error::Dimensions)?.len() + 1;
    let width = discounts.len();
    let matches =
        |matrix: &Matrix, cols| matrix.len() == rows && matrix.iter().all(|r| r.len() == cols);
    if rows == 1
        || width == 0
        || transitions.len() != width
        || transitions.iter().any(|m| !matches(m, rows))
        || head.as_ref().is_some_and(|m| !matches(m, width + 1))
    {
        return Err(Error::Dimensions);
    }
    let weights: Vec<_> = transitions.into_iter().flatten().flatten().collect();
    let policy = match head {
        Some(m) => m.into_iter().flatten().collect(),
        // An existing D+1 square matrix for each action bounds this allocation.
        None => vec![0.; rows * (width + 1)],
    };
    Recurrent::from_affine(&states, &weights, &discounts, &policy)
}
