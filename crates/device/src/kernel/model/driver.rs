//! Both recurrent schedules use the same tree precision as a packed table.

use super::{Real, batch, grouped, rollout, round};
use crate::plan::Plan;
use crate::recurrent::Dispatch;
use crate::{
    BatchedModel, CallbackError, Expansion, Recurrent, StateScalar, TransitionBatch, TypedDynamics,
};
use crate::{Config, Error, Root, results::Output};
use std::hash::Hash;

impl Dispatch for Real {
    fn execute<M: TypedDynamics<S>, S: StateScalar, T: Output>(
        model: &Recurrent<M, Self, S>,
        roots: &[Root],
        config: Config,
        workers: usize,
    ) -> Result<T, Error> {
        let rows = if model.host_step.is_some() {
            batch::BLOCK
        } else {
            crate::plan::CPU_ROWS
        };
        crate::plan::cpu_blocks(
            &model.table,
            roots,
            config,
            workers,
            rows,
            model.shared_roots,
            |plan, group, b| {
                let (capacity, h) = model.workspace(plan)?;
                let mut tree = vec![0; plan.tree];
                let mut data = vec![0.0; plan.data];
                let mut result = vec![0; plan.result];
                let mut scores = vec![0.0; plan.scores];
                let slots = plan.reserve_projections(
                    model
                        .projection_limit
                        .map_or(0, |p| p.cpu_limit(h, config.max_depth)),
                    h,
                    b,
                    config.max_depth,
                );
                let reals = <Real as crate::table::cpu::Cpu>::reals(&plan.reals);
                let scratch = h * (b + slots);
                let mut reward = vec![0.0; model.table.players * b];
                let mut value = vec![0.0; reward.len()];
                let mut prior = vec![0.0; model.table.actions * b];
                if let Some(step) = model.host_step.filter(|s| b >= s.minimum) {
                    let mut latent = vec![S::from_int(0); capacity];
                    let mut pending = vec![0; 3 * b];
                    let mut parents = vec![S::from_int(0); b * h];
                    let mut children = vec![S::from_int(0); b * h];
                    let mut actions = vec![0; b];
                    let mut visits = vec![0; b];
                    let mut actor = vec![0; b];
                    let mut discount = vec![0.; b];
                    let mut r = 0;
                    let last = plan.rounds as u32;
                    loop {
                        for row in 0..b {
                            round::advance(
                                row,
                                r,
                                last,
                                &plan.params,
                                &reals,
                                &model.table.index,
                                &model.table.weights,
                                &model.table.values,
                                &model.initial,
                                &mut tree,
                                &mut data,
                                &mut result,
                                &mut scores,
                                &mut latent,
                                &mut pending,
                                &mut parents,
                                &mut actions,
                                &mut visits,
                                &mut children,
                                &mut reward,
                                &mut value,
                                &mut prior,
                                &mut actor,
                                &mut discount,
                            );
                        }
                        if r == last {
                            break;
                        }
                        if actions.iter().all(|&a| a as usize >= model.table.actions) {
                            // No new expansion remains. Finish all roots in
                            // one last round even for a large visit budget.
                            r = last;
                            continue;
                        }
                        // CUDA callers receive zero-filled buffers. A host
                        // callback must explicitly supply both reply fields.
                        discount.fill(-1.);
                        (step.run)(
                            &model.parameters,
                            crate::HostBatch {
                                width: h,
                                players: model.table.players,
                                actions: model.table.actions,
                                group,
                                rollout_seed: config.rollout_seed,
                                selected: &actions,
                                visits: &visits,
                                parents: &parents,
                                children: &mut children,
                                rewards: &mut reward,
                                values: &mut value,
                                priors: &mut prior,
                                next_players: &mut actor,
                                discounts: &mut discount,
                            },
                        );
                        r += 1;
                    }
                    return plan.finish(&result, &scores, tree, data);
                }
                if slots > 0
                    && b >= 2
                    && model.grouped.unwrap_or(h >= crate::nn::_latent::GROUP_AT)
                    && h >= crate::nn::_latent::TILE
                {
                    grouped(
                        group,
                        slots,
                        &plan.params,
                        &reals,
                        &model.table.index,
                        &model.table.weights,
                        &model.table.values,
                        S::projected(&model.parameters)?,
                        S::projected(&model.initial)?,
                        &mut tree,
                        &mut data,
                        &mut result,
                        &mut scores,
                        &mut vec![0.; capacity],
                        &mut vec![0.; scratch],
                        &mut reward,
                        &mut value,
                        &mut prior,
                    );
                    return plan.finish(&result, &scores, tree, data);
                }
                let mut latent = vec![S::from_int(0); capacity];
                let mut child = vec![S::from_int(0); scratch];
                for row in 0..b {
                    rollout::<M, S, S::Cache>(
                        row,
                        group.original(row),
                        slots,
                        &plan.params,
                        &reals,
                        &model.table.index,
                        &model.table.weights,
                        &model.table.values,
                        &model.parameters,
                        &model.initial,
                        &mut tree,
                        &mut data,
                        &mut result,
                        &mut scores,
                        &mut latent,
                        &mut child,
                        &mut reward,
                        &mut value,
                        &mut prior,
                    );
                }
                plan.finish(&result, &scores, tree, data)
            },
        )
    }

    fn callback<S, E, T: Output, K: Eq + Hash>(
        model: &BatchedModel<S, Self>,
        roots: &[Root],
        config: Config,
        key: Option<&dyn Fn(&S) -> K>,
        predict: &mut impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
    ) -> Result<T, CallbackError<E>> {
        let (plans, rows) =
            Plan::callbacks::<T>(&model.table, roots, config, batch::BLOCK, key.is_some())?;
        batch::run(model, plans, &rows, model.workers().get(), key, predict)
            .map(|out| rows.restore(out))
    }
}
