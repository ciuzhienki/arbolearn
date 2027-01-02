//! Shared deterministic play controls for game and model search.

use arbolearn::search::{Config, Interior, Noise, RootPolicy, Spec, Transform};

pub fn plan<A>(name: &str, budget: u32, seed: u64) -> (Config, Spec<A>) {
    let (rule, width) = name.split_at(1);
    let mut config = Config {
        seed,
        ..Config::default()
    };
    match rule {
        "T" => {}
        "G" => config.transform = Transform::Gumbel,
        "R" => config.interior = Interior::Regularized,
        "U" | "V" => {
            config.interior = Interior::Uct {
                c: if rule == "U" { 0.4 } else { 1.4 },
            }
        }
        "P" | "Q" => {
            config.interior = Interior::Puct {
                c: if rule == "P" { 0.4 } else { 1.25 },
                fpu: 0.2,
                loss: None,
            }
        }
        _ => panic!("unknown search rule"),
    }
    let mut spec = match width {
        "a" => Spec::adaptive(budget),
        "16" => Spec::halving(budget),
        _ => Spec {
            root: RootPolicy::from_candidates(width.parse().expect("invalid width")),
            ..Spec::halving(budget)
        },
    };
    spec.noise = Noise::Zero;
    (config, spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_play_uses_the_original_settings() {
        let (config, spec) = plan::<()>("T16", 32, 0);
        assert_eq!(config, Config::default());
        assert_eq!(config.interior, Interior::Tracking);
        assert_eq!(config.transform, Transform::Standardized);
        assert_eq!(spec.noise, Noise::Zero);
        assert_eq!(spec.root, RootPolicy::Halving { candidates: 16 });
        for (budget, alias) in [(32, "T8"), (128, "T25")] {
            assert_eq!(plan::<()>("Ta", budget, 5), plan(alias, budget, 5));
        }
    }

    #[test]
    fn cross_root_and_interior_rules() {
        for rule in ["T", "R", "P", "Q", "U", "V", "G"] {
            let (a, x) = plan::<u8>(&format!("{rule}0"), 32, 3);
            let (b, y) = plan::<u8>(&format!("{rule}16"), 32, 3);
            assert_eq!(a, b);
            assert_eq!(x.root, RootPolicy::Interior);
            assert_eq!(y.root, RootPolicy::HALVING);
            assert_eq!(x.noise, Noise::Zero);
            assert_eq!(y.noise, Noise::Zero);
        }
    }
}
