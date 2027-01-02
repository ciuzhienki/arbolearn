//! The four development choices are independent of the equipment panels.
//! See ../fronts/selection.tsv, family C.
use arbolearn_device::{Config, RootPolicy, Rule};

pub fn selected(width: usize, mut config: Config) -> (&'static str, Config) {
    match (width, config.budget) {
        (4, 32) => {
            config.rule = Rule::Puct { c: 0.4, fpu: 0.2 };
            ("P16", config)
        }
        (4, 128) => ("T16", config),
        (32, 32 | 128) => {
            config.root = Some(RootPolicy::from_candidates(4));
            ("T4", config)
        }
        _ => unreachable!(),
    }
}
