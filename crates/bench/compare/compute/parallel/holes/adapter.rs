//! Both workers borrow the same columns and use the same search plan.

use crate::world::Table;
use arbolearn_device::{Config, Root, RootPolicy, Rule, Table as Packed, TableColumns, Transform};

pub fn pack(t: &Table) -> Packed {
    Packed::from_columns(TableColumns {
        player: &t.player,
        chance: Some(&t.chance),
        value: &t.value,
        legal: &t.legal,
        priors: &t.priors,
        child: &t.child,
        reward: &t.reward,
        discount: &t.discount,
    })
    .unwrap()
}

include!("plan.rs");
