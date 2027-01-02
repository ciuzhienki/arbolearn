//! Pack both Python row objects and immutable numeric arrays into the same finite model.

use crate::{NativeTable, backend, error, returns::column};
use arbolearn_device::{Edge, Error, F32Table, PackedTable, State, Table, TableColumns};
use pyo3::{exceptions::PyValueError, prelude::*};

type EdgeData = (f64, usize, Vec<f64>, f64);
pub(super) type Node = (usize, bool, Vec<f64>, Vec<Option<EdgeData>>);
pub(super) type Network = (Vec<Vec<f64>>, Vec<f64>);
pub(super) type Buffers<'a> = (
    &'a [u8],
    Option<&'a [u8]>,
    &'a [u8],
    &'a [u8],
    &'a [u8],
    &'a [u8],
    &'a [u8],
    &'a [u8],
);

fn states(rows: Vec<Node>) -> Vec<State> {
    rows.into_iter()
        .map(|(player, chance, value, edges)| State {
            player,
            chance,
            value,
            actions: edges
                .into_iter()
                .map(|e| {
                    e.map(|(prior, child, reward, discount)| Edge {
                        prior,
                        child,
                        reward,
                        discount,
                    })
                })
                .collect(),
        })
        .collect()
}

pub(super) fn rows(rows: Vec<Node>) -> Result<Table, Error> {
    Table::new(&states(rows))
}

// The Python wrapper takes immutable snapshots, so the interpreter can be released while reading these slices. Unaligned buffers use the same copy fallback as trajectory columns.
pub(super) fn columns<R: bytemuck::Pod, T>(
    inputs: Buffers<'_>,
    pack: impl FnOnce(TableColumns<'_, u8, R>) -> Result<T, Error>,
) -> Result<T, Error> {
    let (player, chance, value, legal, priors, child, reward, discount) = inputs;
    pack(TableColumns {
        player: &column::<u32>(player)?,
        chance,
        value: &column::<R>(value)?,
        legal,
        priors: &column::<R>(priors)?,
        child: &column::<u32>(child)?,
        reward: &column::<R>(reward)?,
        discount: &column::<R>(discount)?,
    })
}

pub(super) fn finish(
    table: Table,
    workers: usize,
    cuda: Option<usize>,
    network: Option<Network>,
    lookahead: Option<f64>,
    potential: Option<Vec<Vec<f64>>>,
    center_chance: bool,
) -> PyResult<NativeTable> {
    let table = match network {
        Some((features, weights)) => table.with_mlp(&features, &weights).map_err(error)?,
        None => table,
    };
    let table = if center_chance {
        table.center_chance().map_err(error)?
    } else {
        table
    };
    let table = if let Some(t) = lookahead {
        let rule = arbolearn_device::Boltzmann::new(t)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        table.with_lookahead(rule).map_err(error)?
    } else {
        table
    };
    let table = match potential {
        Some(phi) => table.with_potential(&phi).map_err(error)?,
        None => table,
    };
    NativeTable::from_table(table, workers, cuda)
}

impl NativeTable {
    pub(super) fn from_table(table: Table, workers: usize, cuda: Option<usize>) -> PyResult<Self> {
        Self::from_packed(
            table,
            workers,
            cuda,
            #[cfg(feature = "cuda")]
            |table, device| Box::new(table.into_cuda(device)),
        )
    }

    pub(super) fn single(
        rows: Option<Vec<Node>>,
        buffers: Option<(bool, Buffers<'_>)>,
        workers: usize,
        cuda: Option<usize>,
        compensated: bool,
    ) -> PyResult<Self> {
        let table = match (rows, buffers) {
            (Some(nodes), None) => F32Table::new(&states(nodes)),
            (None, Some((false, inputs))) => columns::<f64, _>(inputs, F32Table::from_columns),
            (None, Some((true, inputs))) => columns::<f32, _>(inputs, F32Table::from_columns),
            _ => return Err(PyValueError::new_err("supply either rows or columns")),
        }
        .map_err(error)?;
        Self::from_single(table, workers, cuda, compensated)
    }

    pub(super) fn from_single(
        mut table: F32Table,
        workers: usize,
        cuda: Option<usize>,
        compensated: bool,
    ) -> PyResult<Self> {
        if compensated {
            table = table.with_compensated_backups();
        }
        Self::from_packed(
            table,
            workers,
            cuda,
            #[cfg(feature = "cuda")]
            |table, device| Box::new(table.into_cuda(device)),
        )
    }

    fn from_packed<F: 'static>(
        table: PackedTable<F>,
        workers: usize,
        cuda: Option<usize>,
        #[cfg(feature = "cuda")] upload: impl FnOnce(PackedTable<F>, usize) -> Box<dyn backend::Engine>,
    ) -> PyResult<Self>
    where
        (PackedTable<F>, usize): backend::Engine,
    {
        let width = table.actions();
        let value_shape = Some((table.states(), table.players()));
        let backend: Box<dyn backend::Engine> = match cuda {
            #[cfg(feature = "cuda")]
            Some(device) => upload(table, device),
            #[cfg(not(feature = "cuda"))]
            Some(_) => return Err(PyValueError::new_err("build with the cuda feature")),
            None => Box::new((table, workers)),
        };
        Ok(Self {
            backend,
            width,
            value_shape,
        })
    }
}
