//! A Go engine that speaks the Go Text Protocol, with the search of this library and random playouts, for matches against other engines.
//!
//! Go uses area scoring, positional superko and multi-stone suicide (Tromp-Taylor).
//! Set the budget with `--visits N` and positive batch sizes with `--playouts N` and `--packet N`. Use `--candidates N` for sequential halving (16 by default), or zero for the interior rule at the root. The older `--tracking` flag also sets zero candidates.
//! Below the root choose tracking (default), `--uct` with `--c-uct X` (2), or `--puct` with `--c-puct X` (1.25), `--fpu X` (0.2) and optional `--virtual-loss`. Add `--widening` to limit the choices below the root.
//! Other options include `--sample-plies N`, `--c-visit X`, `--c-scale X`, `--jitter` to randomize tied priors, `--random` for random moves, `--extend N` to continue under the interior rule, `--seed N` and `--keyless` for tree search.

use std::io::{BufRead, Write};

use arbolearn::alloc::Sigma;
use arbolearn_go::engine::{Engine, GoState, Keyless, Settings};
use arbolearn_go::go::{Go, MAX_SIZE, from_gtp, parse_color, to_gtp};
use arbolearn_go::options::Options;

const COMMANDS: &[&str] = &[
    "protocol_version",
    "name",
    "version",
    "known_command",
    "list_commands",
    "boardsize",
    "clear_board",
    "komi",
    "play",
    "genmove",
    "final_score",
    "quit",
];

fn options() -> Result<(Settings, bool), String> {
    let mut args = Options::parse(std::env::args().skip(1))?;
    let keyless = args.flag("--keyless")?;
    let base = Settings::default();
    let settings = Settings {
        playouts: args.option("--playouts", base.playouts)?,
        sample_plies: args.option("--sample-plies", base.sample_plies)?,
        // Without a seed, each process draws its own, so that the games of a match differ even against a deterministic opponent.
        seed: fresh_seed(),
        sigma: Sigma {
            c_visit: args.option("--c-visit", base.sigma.c_visit)?,
            c_scale: args.option("--c-scale", base.sigma.c_scale)?,
        },
        extend: args.option("--extend", base.extend)?,
        random: args.flag("--random")?,
        ..base
    };
    Ok((args.search(settings)?, keyless))
}

fn main() {
    let (settings, keyless) = options().unwrap_or_else(|message| {
        eprintln!("gtp: {message}");
        std::process::exit(2);
    });
    let result = if keyless {
        serve::<Keyless>(settings)
    } else {
        serve::<Go>(settings)
    };
    if let Err(err) = result {
        eprintln!("gtp: {err}");
        std::process::exit(1);
    }
}

/// A seed from the clock and the process.
fn fresh_seed() -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    nanos ^ u64::from(std::process::id()).rotate_left(32)
}

fn serve<G: GoState>(settings: Settings) -> std::io::Result<()> {
    let mut size = 9_u8;
    let mut engine: Engine<G> =
        Engine::new(Go::new(size, 7.5).map_err(std::io::Error::other)?, settings);
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line?;
        let line = line.split('#').next().unwrap_or("").trim().to_string();
        if line.is_empty() {
            continue;
        }
        let mut words: Vec<&str> = line.split_whitespace().collect();
        let id = words
            .first()
            .filter(|w| w.chars().all(|c| c.is_ascii_digit()))
            .map(|w| (*w).to_string());
        if id.is_some() {
            words.remove(0);
        }
        let (command, rest) = match words.split_first() {
            Some((c, r)) => (*c, r),
            None => continue,
        };
        let reply: Result<String, String> = match command {
            "protocol_version" => Ok("2".into()),
            "name" => Ok("arbolearn".into()),
            "version" => Ok(env!("CARGO_PKG_VERSION").into()),
            "known_command" => Ok(COMMANDS.contains(rest.first().unwrap_or(&"")).to_string()),
            "list_commands" => Ok(COMMANDS.join("\n")),
            "boardsize" => match rest.first().and_then(|s| s.parse::<u8>().ok()) {
                Some(s) if (2..=MAX_SIZE).contains(&s) => {
                    size = s;
                    engine.reset(Go::new(size, engine.go().komi()).map_err(std::io::Error::other)?);
                    Ok(String::new())
                }
                _ => Err("unacceptable size".into()),
            },
            "clear_board" => {
                engine.reset(Go::new(size, engine.go().komi()).map_err(std::io::Error::other)?);
                Ok(String::new())
            }
            "komi" => match rest.first().and_then(|s| s.parse::<f32>().ok()) {
                Some(k) if engine.set_komi(k) => Ok(String::new()),
                _ => Err("syntax error".into()),
            },
            "play" => match (
                rest.first().and_then(|c| parse_color(c)),
                rest.get(1).and_then(|v| from_gtp(v, size)),
            ) {
                (Some(color), Some(mv)) => {
                    if engine.play(color, mv) {
                        Ok(String::new())
                    } else {
                        Err("illegal move".into())
                    }
                }
                _ => Err("syntax error".into()),
            },
            "genmove" => match rest.first().and_then(|c| parse_color(c)) {
                Some(color) => engine
                    .genmove(color)
                    .map_err(|err| format!("search failed ({err})"))
                    .and_then(|mv| to_gtp(mv, size).ok_or_else(|| "invalid engine move".into())),
                None => Err("syntax error".into()),
            },
            "final_score" => {
                let score = engine.go().score();
                Ok(if score > 0.0 {
                    format!("B+{score}")
                } else if score < 0.0 {
                    format!("W+{}", -score)
                } else {
                    "0".into()
                })
            }
            "quit" => {
                write!(out, "={}\n\n", id.as_deref().unwrap_or(""))?;
                out.flush()?;
                return Ok(());
            }
            _ => Err("unknown command".into()),
        };
        let id = id.as_deref().unwrap_or("");
        match reply {
            Ok(text) if text.is_empty() => write!(out, "={id}\n\n")?,
            Ok(text) => write!(out, "={id} {text}\n\n")?,
            Err(text) => write!(out, "?{id} {text}\n\n")?,
        }
        out.flush()?;
    }
    Ok(())
}
