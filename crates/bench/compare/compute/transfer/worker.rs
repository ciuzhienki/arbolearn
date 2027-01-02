//! Collect paired stage decisions on a CPU.
//! usage: transfer (pilot|blind) FIRST COUNT

mod policy;
#[cfg(test)]
mod tests;
mod world;

use arbolearn::rng::Rng;
use policy::{Player, code, discover, match_routes, menus};
use std::{
    env,
    fmt::Write as _,
    io::{self, Write},
    process,
};
use world::{BLIND, Lab, Law, PILOT, Trial};

fn digit(value: usize) -> char {
    char::from_digit(value as u32, 16).expect("one digit")
}

fn history(seed: u64, laws: &[Law], output: &mut impl Write) -> io::Result<()> {
    let mut rng = Rng::new(seed);
    let mut source = Lab::new(&mut rng);
    let mut target = Lab::new(&mut rng);
    let paths = source.demonstrate(&mut rng, if seed.is_multiple_of(2) { 90 } else { 35 });
    let demos = paths
        .iter()
        .map(|p| digit(code(p) + 8 * usize::from(p.gain > 0.)))
        .collect::<String>();
    let library = discover(&paths);
    let original = source.probe(0, &mut rng);
    for &law in laws {
        let before = target.calls;
        let observed = target.probe(law.flip, &mut rng);
        let probes = target.calls - before;
        let map = match_routes(original, observed);
        let correct = map.map_or(0, |m| source.correct(&target, m));
        let label = map.map_or_else(|| "-".to_string(), |m| m.map(digit).into_iter().collect());
        let menus = menus(&paths, library, observed, map);
        for horizon in [12, 48] {
            let tapes: [_; 8] = std::array::from_fn(|_| Trial::draw(horizon, &mut rng));
            let mut row = format!(
                "{seed}\t{}\t{horizon}\t{}\t{probes}\t{demos}\t{}\t{}\t{}\t{label}\t{correct}",
                law.name, source.calls, library.full, library.first, library.positive
            );
            for menu in menus {
                for window in [1, 4, 48, 0] {
                    for bonus in [0., 0.25, 1.] {
                        let before = target.calls;
                        let (mut score, mut wins, mut misses) = (0, 0, 0);
                        let mut plans = String::with_capacity(horizon * 8);
                        for tape in &tapes {
                            let mut player = Player::new(menu);
                            for &trial in tape {
                                let plan = player.choose(trial.cue, window, bonus);
                                let reward = target.play(plan, trial, law);
                                player.update(trial.cue, plan, reward);
                                score += reward;
                                wins += i32::from(reward == 2);
                                misses += i32::from(reward == -2);
                                plans.push(digit(plan));
                            }
                        }
                        let calls = target.calls - before;
                        write!(row, "\t{score},{wins},{misses},{calls},{plans}").expect("string");
                    }
                }
            }
            writeln!(output, "{row}")?;
        }
    }
    Ok(())
}

fn arguments() -> Option<(&'static [Law], std::ops::Range<u64>)> {
    let mut args = env::args().skip(1);
    let laws: &[Law] = match args.next()?.as_str() {
        "pilot" => &PILOT,
        "blind" => &BLIND,
        _ => return None,
    };
    let first: u64 = args.next()?.parse().ok()?;
    let count: u64 = args.next()?.parse().ok()?;
    if count == 0 || args.next().is_some() {
        return None;
    }
    Some((laws, first..first.checked_add(count)?))
}

fn main() -> io::Result<()> {
    let Some((laws, seeds)) = arguments() else {
        eprintln!("usage: transfer (pilot|blind) FIRST COUNT");
        process::exit(2);
    };
    let mut output = io::BufWriter::new(io::stdout().lock());
    for seed in seeds {
        history(seed, laws, &mut output)?;
    }
    output.flush()
}
