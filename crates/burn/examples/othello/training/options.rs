//! Parse the controls that vary independently of the training corpus.

use super::{Case, Result, SEED, Schedule, ValueRoots, input};

#[derive(Debug, PartialEq)]
pub(super) struct FitOptions<'a> {
    pub init_seed: u64,
    pub shuffle_seed: Option<u64>,
    pub extra: Option<&'a str>,
    pub augment: Option<&'a str>,
    pub math: Option<&'a str>,
}

impl FitOptions<'_> {
    pub(super) fn schedule(
        &self,
        train: &[Case],
        test: &[Case],
        epochs: usize,
        source: &str,
    ) -> Result<Schedule> {
        let mut schedule = Schedule::shuffled(train, test, epochs, source, self.shuffle_seed)?;
        schedule.set_views(self.augment)?;
        if let Some(path) = self.extra {
            let rows = serde_json::from_reader(input(path)?)?;
            schedule.use_value_roots(ValueRoots::new(rows, train, test)?)?;
        }
        Ok(schedule)
    }
}

pub(super) fn parse(args: &[String], packed: bool) -> Result<FitOptions<'_>> {
    let (options, rest) = prefix(args, packed)?;
    if let Some(flag) = rest.first() {
        return Err(format!("unknown training option {flag}").into());
    }
    Ok(options)
}

pub(super) fn prefix(mut args: &[String], packed: bool) -> Result<(FitOptions<'_>, &[String])> {
    let math = match args {
        [mode, rest @ ..] if packed && !mode.starts_with("--") => {
            args = rest;
            Some(mode.as_str())
        }
        _ => None,
    };
    let mut init_seed = None;
    let mut shuffle_seed = None;
    let mut extra = None;
    let mut augment = None;
    while let [flag, rest @ ..] = args {
        let argument = || match rest {
            [value, tail @ ..] if !value.starts_with("--") => Ok((value.as_str(), tail)),
            _ => Err(format!("missing argument to {flag}")),
        };
        args = match flag.as_str() {
            "--value-roots" if extra.is_none() => {
                let (path, tail) = argument()?;
                extra = Some(path);
                tail
            }
            "--init-seed" | "--shuffle-seed" => {
                let (value, tail) = argument()?;
                let seed = if flag == "--init-seed" {
                    &mut init_seed
                } else {
                    &mut shuffle_seed
                };
                if seed.replace(value.parse()?).is_some() {
                    return Err(format!("repeated {flag}").into());
                }
                tail
            }
            "--d4" | "--d4-cycle" | "--d4-balanced" | "--d4-alternate" if augment.is_none() => {
                augment = flag.strip_prefix("--");
                rest
            }
            "--value-roots" | "--d4" | "--d4-cycle" | "--d4-balanced" | "--d4-alternate" => {
                return Err(format!("repeated {flag}").into());
            }
            _ => break,
        };
    }
    Ok((
        FitOptions {
            init_seed: init_seed.unwrap_or(SEED),
            shuffle_seed,
            extra,
            augment,
            math,
        },
        args,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn controls_are_independent_of_order() -> Result<()> {
        let first = [
            "winograd",
            "--init-seed",
            "0",
            "--shuffle-seed",
            "13",
            "--d4",
            "--value-roots",
            "other",
        ]
        .map(str::to_owned);
        let second = [
            "winograd",
            "--value-roots",
            "other",
            "--d4",
            "--init-seed",
            "0",
            "--shuffle-seed",
            "13",
        ]
        .map(str::to_owned);
        let expected = FitOptions {
            math: Some("winograd"),
            extra: Some("other"),
            augment: Some("d4"),
            init_seed: 0,
            shuffle_seed: Some(13),
        };
        assert_eq!(parse(&first, true)?, expected);
        assert_eq!(parse(&second, true)?, expected);
        assert!(parse(&second, false).is_err());
        let default = parse(&[], false)?;
        assert_eq!(default.init_seed, SEED);
        assert!(default.math.is_none());
        Ok(())
    }
    #[test]
    fn reject_repeated_or_incomplete_controls() {
        for invalid in [
            "--init-seed",
            "--shuffle-seed 1 --shuffle-seed 1",
            "--shuffle-seed --d4",
            "--shuffle-seed 18446744073709551616",
            "--init-seed -1",
            "--init-seed 0.5",
            "--init-seed 18446744073709551616",
            "--init-seed 0 --init-seed 1",
            "--d4-cycle --d4",
            "--d4-balanced --d4",
            "--d4-cycle --d4-balanced",
            "--d4-alternate --d4",
            "--d4-cycle --d4-alternate",
            "--value-roots",
            "--value-roots --d4",
            "--value-roots a --value-roots b",
            "--unrecognized",
        ] {
            let args: Vec<_> = invalid.split_whitespace().map(str::to_owned).collect();
            assert!(parse(&args, true).is_err(), "{invalid}");
        }
    }
}
