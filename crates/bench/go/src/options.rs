//! Common search options for the Go player and the paired match runner.

use crate::engine::Settings;
use arbolearn::search::Interior;
use std::{collections::BTreeMap, str::FromStr};

/// Parse program-specific options first, then consume the remaining search
/// options and reject any unrecognized argument before running a match.
pub struct Options(BTreeMap<String, Option<String>>);

impl Options {
    /// Take arguments after the program name. Keep a missing value distinct
    /// from an absent option, even if a different switch follows immediately.
    pub fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut fields = BTreeMap::new();
        let mut args = args.peekable();
        while let Some(flag) = args.next() {
            if !flag.starts_with("--") {
                return Err(format!("unexpected argument {flag:?}"));
            }
            let value = args.next_if(|v| !v.starts_with("--"));
            if let Some(previous) = fields.get(&flag) {
                if previous != &value {
                    return Err(format!("conflicting values for {flag}"));
                }
            } else {
                fields.insert(flag, value);
            }
        }
        Ok(Self(fields))
    }

    /// Use the default only if the option was omitted.
    pub fn option<T: FromStr>(&mut self, flag: &str, default: T) -> Result<T, String> {
        match self.0.remove(flag) {
            None => Ok(default),
            Some(None) => Err(format!("{flag} requires a value")),
            Some(Some(value)) => value
                .parse()
                .map_err(|_| format!("invalid value {value:?} for {flag}")),
        }
    }

    pub fn flag(&mut self, flag: &str) -> Result<bool, String> {
        match self.0.remove(flag) {
            None => Ok(false),
            Some(None) => Ok(true),
            Some(Some(_)) => Err(format!("{flag} takes no value")),
        }
    }

    /// Choose the interior rule independently of the number of root candidates.
    pub fn search(mut self, defaults: Settings) -> Result<Settings, String> {
        let uct = self.flag("--uct")?;
        let puct = self.flag("--puct")?;
        let loss = self.flag("--virtual-loss")?;
        if !puct && (loss || self.0.contains_key("--fpu") || self.0.contains_key("--c-puct")) {
            return Err("--virtual-loss, --fpu and --c-puct require --puct".into());
        }
        let interior = match (uct, puct) {
            (true, true) => return Err("choose either --uct or --puct".into()),
            (true, false) => Interior::Uct {
                c: self.option("--c-uct", 2.0)?,
            },
            (false, _) if self.0.contains_key("--c-uct") => {
                return Err("--c-uct requires --uct".into());
            }
            (false, true) => Interior::Puct {
                c: self.option("--c-puct", 1.25)?,
                fpu: self.option("--fpu", 0.2)?,
                loss: loss.then_some(-1.0),
            },
            (false, false) => defaults.interior,
        };
        let tracking = self.flag("--tracking")?;
        let candidates = self.option(
            "--candidates",
            if tracking { 0 } else { defaults.candidates },
        )?;
        if tracking && candidates != 0 {
            return Err("--tracking conflicts with nonzero --candidates".into());
        }
        let settings = Settings {
            visits: self.option("--visits", defaults.visits)?,
            packet: self.option("--packet", defaults.packet)?,
            seed: self.option("--seed", defaults.seed)?,
            candidates,
            interior,
            progressive_widening: self.flag("--widening")?,
            jitter: self.flag("--jitter")?,
            ..defaults
        };
        if let Some(flag) = self.0.keys().next() {
            return Err(format!("unknown option {flag}"));
        }
        // Both components otherwise silently promote a zero request to one.
        if settings.packet == 0 {
            return Err("--packet must be positive".into());
        }
        if settings.playouts == 0 {
            return Err("--playouts must be positive".into());
        }
        settings
            .spec(0)
            .validate(&settings.config(settings.seed))
            .map_err(|error| {
                format!("{error} (check --c-uct, --c-puct, --fpu, --c-visit and --c-scale)")
            })?;
        Ok(settings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Settings, String> {
        Options::parse(line.split_whitespace().map(str::to_owned))?.search(Settings::default())
    }

    #[test]
    fn the_interior_rule_does_not_override_root_halving() -> Result<(), String> {
        let base = parse("")?;
        assert_eq!(base.interior, Interior::Tracking);
        assert!(!base.progressive_widening);
        let uct = parse("--uct")?;
        assert_eq!(uct.interior, Interior::Uct { c: 2.0 });
        assert_eq!(uct.candidates, 16);
        let all = parse("--uct --c-uct 0 --candidates 0 --widening")?;
        assert_eq!(all.interior, Interior::Uct { c: 0.0 });
        assert!(all.progressive_widening);
        assert_eq!(all.candidates, 0);
        let puct = parse("--tracking --puct --virtual-loss")?;
        assert_eq!(puct.candidates, 0);
        assert_eq!(
            puct.interior,
            Interior::Puct {
                c: 1.25,
                fpu: 0.2,
                loss: Some(-1.0),
            }
        );
        Ok(())
    }

    #[test]
    fn zero_budget_and_signed_fpu_keep_their_search_meaning() -> Result<(), String> {
        let settings =
            parse("--visits 0 --candidates 0 --tracking --puct --fpu -0.5 --c-puct 0 --seed 0")?;
        assert_eq!(settings.spec(0).budget, Some(0));
        assert_eq!(
            settings.spec(0).root,
            arbolearn::search::RootPolicy::Interior
        );
        assert_eq!(
            settings.interior,
            Interior::Puct {
                c: 0.,
                fpu: -0.5,
                loss: None,
            }
        );
        let max = parse("--visits 4294967295 --packet 4294967295 --seed 18446744073709551615")?;
        assert_eq!(max.visits, u32::MAX);
        assert_eq!(max.packet, u32::MAX);
        assert_eq!(max.seed, u64::MAX);
        Ok(())
    }

    #[test]
    fn missing_malformed_or_ambiguous_options_never_select_defaults() {
        for line in [
            "--visits",
            "--visits --uct",
            "--visits 4294967296",
            "--visits -1",
            "--packet 0",
            "--packet many",
            "--candidates 2.5",
            "--tracking --candidates missing",
            "--candidates 1 --tracking",
            "--seed 18446744073709551616",
            "--seed 2 --seed 3",
            "--jitter false",
            "--visits=123",
            "--vists 10",
            "42",
        ] {
            assert!(parse(line).is_err(), "{line}");
        }
    }

    #[test]
    fn invalid_search_settings_fail_before_a_game_starts() {
        for line in [
            "--uct --puct",
            "--uct --virtual-loss",
            "--uct --c-uct",
            "--uct --c-uct -1",
            "--uct --c-uct NaN",
            "--puct --c-puct inf",
            "--puct --fpu NaN",
            "--virtual-loss",
            "--c-uct 2",
        ] {
            assert!(parse(line).is_err(), "{line}");
        }
    }
}
