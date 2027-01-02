//! Plan from a fixed table or a resident recurrent model.

use super::{CubeElement, CudaModel, CudaTable, Precision};
use crate::{Config, ForestPlanner, StateScalar, TypedDynamics};
use arbolearn::{rl::planning::TreePlanner, root::TreePolicy, utility::Utility};
use cubecl::prelude::Float;

impl<F: Precision + CubeElement> CudaTable<'_, F> {
    /// As [`crate::Table::tree_planner`], with search and backup on the GPU.
    pub fn tree_planner<U: Utility>(
        &self,
        config: Config,
        policy: TreePolicy,
    ) -> TreePlanner<ForestPlanner<'_, U>> {
        ForestPlanner::device(&self.table, config, policy, move |roots| {
            self.search_forest(roots, config)
        })
    }
}

impl<M: TypedDynamics<S>, S: StateScalar + CubeElement, F: Precision + Float + CubeElement>
    CudaModel<'_, M, F, S>
{
    /// As [`crate::Recurrent::tree_planner`], with search and backup on the GPU.
    pub fn tree_planner<U: Utility>(
        &self,
        config: Config,
        policy: TreePolicy,
    ) -> TreePlanner<ForestPlanner<'_, U>> {
        ForestPlanner::device(self.root_table(), config, policy, move |roots| {
            self.search_forest(roots, config)
        })
    }
}
