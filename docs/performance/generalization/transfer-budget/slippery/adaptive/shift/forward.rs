//! Check all six scores in each stored policy without linking to the planner.
//! Check the archive digests first. Compile with `rustc --edition 2024 -O forward.rs`.
//! Pipe complete histories in any order. For example, run `xz -dc histories-*.csv.xz | ./forward --expect 64`.
//! Within a history, keep the collector's law, menu, offset, cap, and rule order.
//! Reuse counts include menu aliases and implicit branches of Guard and Escape.

use std::collections::HashSet;
use std::io::{self, BufRead};

const LIVE: usize = 37;
const RESET: usize = 36;
const LIMIT: usize = 12;
const SHIFT: [f64; 5] = [1., 0.99, 0.9, 0.7, 1. / 3.];
const REFIT: [f64; 7] = [1., 0.99, 0.97, 0.95, 0.9, 0.7, 1. / 3.];
const GAP: [f64; 7] = [0.88, 0.86, 0.85, 0.84, 0.83, 0.82, 0.8];
const MENUS: [&str; 4] = ["none", "manual", "identity", "learned"];

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn step(s: usize, direction: usize) -> usize {
    match direction {
        0 if s >= 12 => s - 12,
        1 if s % 12 < 11 => s + 1,
        2 if s < 36 => s + 12,
        3 if s % 12 > 0 => s - 1,
        _ => s,
    }
}

// A node records the cell and the number of primitives since initiation. The outer policy acts at age zero.
fn forward(p: f64, inner: &[u8], outer: &[u8], horizon: usize) -> [f64; 6] {
    let side = (1. - p) / 2.;
    let mut edges = Vec::new();
    let ages = if outer.contains(&b'4') { LIMIT } else { 1 };
    for age in 0..ages {
        for s in 0..LIVE {
            let using = age > 0 || outer[s] == b'4';
            if using && inner[s] == b'-' {
                continue;
            }
            let code = if using { inner[s] } else { outer[s] };
            let action = usize::from(code - b'0');
            let branches = [0, 1, 3].map(|turn| {
                let cell = step(s, (action + turn) % 4);
                let fall = (37..47).contains(&cell);
                let dest = if fall { RESET } else { cell };
                let next = if dest == 47 {
                    LIVE * LIMIT // absorbing goal
                } else if using && age + 1 < LIMIT && inner[dest] != b'-' {
                    (age + 1) * LIVE + dest
                } else {
                    dest
                };
                (next, fall, if turn == 0 { p } else { side })
            });
            edges.push((age * LIVE + s, branches));
        }
    }

    // Two starting distributions, each with total and never-fallen mass.
    let mut now = [[0.; 4]; LIVE * LIMIT + 1];
    let mut later = now;
    for mass in &mut now[..LIVE] {
        mass[..2].fill(1. / LIVE as f64);
    }
    now[RESET][2..].fill(1.);
    let mut result = [0.; 6];
    for _ in 0..horizon {
        // Charge all unfinished paths together to avoid adding tiny costs to a penalty near 6,400.
        let mut falls = [0.; 2];
        for &(i, branches) in &edges {
            let mass = std::mem::take(&mut now[i]);
            if mass[0] == 0. {
                continue;
            }
            for (next, fall, prob) in branches {
                let dest = &mut later[next];
                for start in 0..2 {
                    let weight = prob * mass[2 * start];
                    let clean = prob * mass[2 * start + 1];
                    dest[2 * start] += weight;
                    if fall {
                        falls[start] += weight;
                        result[3 * start + 2] += clean;
                    } else {
                        dest[2 * start + 1] += clean;
                    }
                }
            }
        }
        result[0] -= 1. - result[1] + 99. * falls[0];
        result[3] -= 1. - result[4] + 99. * falls[1];
        std::mem::swap(&mut now, &mut later);
        // Terminal mass has no subsequent action or time cost.
        let goal = std::mem::take(&mut now[LIVE * LIMIT]);
        result[1] += goal[0];
        result[4] += goal[2];
    }
    result
}

#[derive(Debug, Default)]
struct Stats {
    histories: usize,
    rows: usize,
    reused: usize,
    max_error: f64,
}

struct Menu<'a> {
    p: f64,
    mask: u64,
    inner: &'a [u8],
}

impl<'a> Menu<'a> {
    fn new(p: f64, bits: &str, commands: &'a str) -> Result<Self> {
        let mask: u64 = bits.parse()?;
        let inner = commands.as_bytes();
        let mut directions = inner.iter().filter(|&&a| a != b'-');
        let direction = directions.next();
        if mask >> LIVE != 0
            || inner.len() != LIVE
            || !directions.all(|a| Some(a) == direction)
            || !inner
                .iter()
                .enumerate()
                .all(|(s, a)| (b'0'..=b'3').contains(a) || (*a == b'-' && mask & (1 << s) == 0))
        {
            return Err("invalid option".into());
        }
        Ok(Self { p, mask, inner })
    }

    fn score(&self, row: &[&str], stats: &mut Stats) -> Result<[u8; LIVE]> {
        let (actions, expected) = row.split_first().ok_or("missing action")?;
        let outer: [u8; LIVE] = actions.as_bytes().try_into()?;
        if expected.len() != 6
            || !outer.iter().enumerate().all(|(s, a)| {
                (b'0'..=b'3').contains(a) || (*a == b'4' && self.mask & (1 << s) != 0)
            })
        {
            return Err("invalid score or action".into());
        }
        let scores = forward(self.p, self.inner, &outer, 64);
        for (k, value) in scores.into_iter().enumerate() {
            // A truncated final zero would otherwise parse to the same f64.
            let fixed = expected[k]
                .split_once('.')
                .is_some_and(|(whole, decimals)| {
                    let digits = whole.strip_prefix('-').unwrap_or(whole);
                    !digits.is_empty()
                        && digits.bytes().all(|b| b.is_ascii_digit())
                        && decimals.len() == 9
                        && decimals.bytes().all(|b| b.is_ascii_digit())
                });
            let error = (value - expected[k].parse::<f64>()?).abs();
            // CSV rounds to nine places. Leave 5e-11 for accumulated f64 error.
            if !fixed || !error.is_finite() || error > 5.5e-10 {
                return Err(format!("metric {k} expected {value:.14} in {}", row.join(",")).into());
            }
            stats.max_error = stats.max_error.max(error);
        }
        stats.rows += 1;
        Ok(outer)
    }

    fn regular(
        &self,
        tag: &str,
        take: &mut impl FnMut() -> Result<String>,
        stats: &mut Stats,
    ) -> Result<()> {
        let trials = if tag == "shift" { 56 } else { 12 };
        for i in 0..trials * 8 {
            let line = take()?;
            let row = line.split(',').collect::<Vec<_>>();
            let cap = [96, 768][i / 4 % 2];
            let rule = i % 4;
            if row.len() != 13
                || row[0] != tag
                || row[1] != "row"
                || row[2].parse::<usize>()? != i / 8
                || row[3].parse::<usize>()? != cap
                || row[4].parse::<usize>()? != rule
            {
                return Err(format!("unexpected record {line}").into());
            }
            let limit = LIVE * (cap / 2);
            let max = limit + (LIMIT - 1) * self.mask.count_ones() as usize;
            let valid = match rule {
                2 if tag == "shift" => limit..=max,
                3 => LIVE * 4..=max,
                _ => 0..=0,
            };
            if !valid.contains(&row[5].parse::<usize>()?) {
                return Err("invalid probe count".into());
            }
            self.score(&row[6..], stats)?;
        }
        Ok(())
    }

    fn local(
        &self,
        tag: &str,
        calibration: &Calibration,
        take: &mut impl FnMut() -> Result<String>,
        stats: &mut Stats,
    ) -> Result<()> {
        let escape = tag == "escape";
        let kind = if escape { "guard" } else { "adaptive" };
        let metadata = if escape { 2 } else { 0 };
        for i in 0..12 {
            for (cap, threshold) in [(96, 18), (768, 0)] {
                let line = take()?;
                let row = line.split(',').collect::<Vec<_>>();
                if row.len() != 4 + LIVE + metadata + 7
                    || row[0..2] != [tag, kind]
                    || row[2].parse::<usize>()? != i
                    || row[3].parse::<usize>()? != cap
                {
                    return Err(format!("unexpected {kind} row {line}").into());
                }
                let all = calibration.disagreements > threshold;
                let guard_uses_probe: [bool; LIVE] =
                    std::array::from_fn(|s| all || calibration.falls[s] >= b'4');
                for (s, count) in row[4..4 + LIVE].iter().enumerate() {
                    let limit = cap / 2 + (LIMIT - 1) * ((self.mask >> s) & 1) as usize;
                    let valid = if !escape || guard_uses_probe[s] {
                        4..=limit
                    } else {
                        0..=0
                    };
                    if !valid.contains(&count.parse::<usize>()?) {
                        return Err(format!("invalid probe count for cell {s}").into());
                    }
                }
                let cells = &row[4 + LIVE..];
                let base = self.score(&cells[metadata..], stats)?;
                let mut read = |prefix: &str| -> Result<[u8; LIVE]> {
                    let line = take()?;
                    let cells = line
                        .strip_prefix(prefix)
                        .ok_or_else(|| format!("expected {prefix}"))?;
                    self.score(&cells.split(',').collect::<Vec<_>>(), stats)
                };
                if escape {
                    let moved = escape_policy(
                        base,
                        &guard_uses_probe,
                        &calibration.falls,
                        cells[0],
                        cells[1],
                    )?;
                    if moved == base {
                        stats.reused += 1;
                    } else if moved != read("escape,move,")? {
                        return Err("move disagrees with observed exits".into());
                    }
                } else if all {
                    stats.reused += 2; // Revised and Guard both reuse Adaptive.
                } else {
                    let whole = read("tail,whole,")?;
                    let guard = std::array::from_fn(|s| {
                        if guard_uses_probe[s] {
                            base[s]
                        } else {
                            whole[s]
                        }
                    });
                    if guard == whole || guard == base {
                        stats.reused += 1;
                    } else if guard != read("tail,guard,")? {
                        return Err("local guard disagrees with calibration".into());
                    }
                }
            }
        }
        Ok(())
    }
}

// Check actions as well as scores because two actions can leave the agent in the same cell.
fn escape_policy(
    mut guard: [u8; LIVE],
    probed: &[bool; LIVE],
    setup: &[u8; LIVE],
    exits: &str,
    falls: &str,
) -> Result<[u8; LIVE]> {
    fn decode(text: &str) -> Result<[u8; LIVE]> {
        let mut bits: [u8; LIVE] = text.as_bytes().try_into()?;
        for value in &mut bits {
            *value = match *value {
                b'0'..=b'9' => *value - b'0',
                b'a'..=b'f' => *value - b'a' + 10,
                _ => return Err("invalid primitive mask".into()),
            };
        }
        Ok(bits)
    }
    let exits = decode(exits)?;
    let falls = decode(falls)?;
    for (s, command) in guard.iter_mut().enumerate() {
        if !probed[s] && (exits[s] | falls[s]) != 0 {
            return Err("unexpected observations without probes".into());
        }
        if probed[s] && setup[s] != b'0' && falls[s] == 0 {
            return Err("missing calibration fall in observations".into());
        }
        let allowed = exits[s] & !falls[s];
        if *command != b'4' && exits[s] & (1 << (*command - b'0')) == 0 && allowed.is_power_of_two()
        {
            *command = b'0' + allowed.trailing_zeros() as u8;
        }
    }
    Ok(guard)
}

struct Calibration {
    disagreements: usize,
    falls: [u8; LIVE],
}

fn calibration(
    tag: &str,
    id: usize,
    law: usize,
    p: f64,
    line: &str,
) -> Result<Option<Calibration>> {
    let fields = line.split(',').collect::<Vec<_>>();
    let [kind, "pilot", h, index, n, data] = fields.as_slice() else {
        return Err("missing calibration".into());
    };
    let disagreements = n.parse::<usize>()?;
    if tag != *kind
        || id != h.parse::<usize>()?
        || law != index.parse::<usize>()?
        || disagreements > LIVE * 4 * 8
        || (p == 1. && disagreements > 0)
    {
        return Err("invalid calibration".into());
    }
    if tag == "refit" {
        if data.parse::<usize>()? != usize::from(disagreements > LIVE) {
            return Err("invalid gate".into());
        }
        return Ok(None);
    }
    let falls: [u8; LIVE] = data.as_bytes().try_into()?;
    if !falls.iter().all(|x| (b'0'..=b'8').contains(x))
        || falls
            .iter()
            .map(|&x| (x - b'0').min(b'8' - x) as usize)
            .sum::<usize>()
            > disagreements
    {
        return Err("invalid calibration falls".into());
    }
    Ok(Some(Calibration {
        disagreements,
        falls,
    }))
}

fn source(tag: &str, id: usize, fields: &[&str]) -> Result<()> {
    let (visits, data) = match (tag, fields) {
        ("shift", [p, data @ ..]) if p.parse::<f64>()? == [0.9, 0.55][id % 2] => {
            ([16, 4][id % 2], data)
        }
        ("refit", data) => ([8, 2][id % 2], data),
        _ => return Err("invalid source".into()),
    };
    let values = data
        .iter()
        .map(|v| v.parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let [budget, 8, wins, steps, work, starts @ ..] = values.as_slice() else {
        return Err("invalid training history".into());
    };
    if *budget != visits
        || *wins > 8
        || !(8..=512).contains(steps)
        || !(1..=visits * steps).contains(work)
        || starts.len() != if tag == "shift" { 0 } else { 2 }
        || starts.iter().any(|&n| n > 11 || (*wins < 2 && n != 0))
    {
        return Err("invalid source counts".into());
    }
    Ok(())
}

// The two gap panels reuse the Escape record format, including its law indices.
fn escape_laws(id: usize) -> &'static [f64; 7] {
    match id {
        2000..=2095 | 2200..=2295 => &GAP,
        _ => &REFIT,
    }
}

fn audit(input: impl BufRead, expected: Option<usize>) -> Result<Stats> {
    let mut seen = HashSet::new();
    let mut stats = Stats::default();
    let mut lines = input.lines();
    while let Some(first) = lines.next().transpose()? {
        let fields = first.split(',').collect::<Vec<_>>();
        let mut take = || -> Result<String> { Ok(lines.next().ok_or("incomplete history")??) };
        let [tag, kind, number, rest @ ..] = fields.as_slice() else {
            return Err("missing history".into());
        };
        let tag = *tag;
        let id = number.parse::<usize>()?;
        let (laws, menus, rules): (&[f64], usize, usize) = match (tag, *kind) {
            ("shift", "source") => (&SHIFT, 4, 4),
            ("refit", "source") => (&REFIT, 3, 4),
            ("tail", "pilot") => (&REFIT, 3, 3),
            ("escape", "pilot") => (escape_laws(id), 3, 2),
            _ => return Err("unknown study or missing history".into()),
        };
        if !seen.insert((tag.to_owned(), id)) {
            return Err(format!("duplicate {tag} history {id}").into());
        }
        if *kind == "source" {
            source(tag, id, rest)?;
        }
        for (law, &p) in laws.iter().enumerate() {
            let pilot = match tag {
                "shift" => None,
                "tail" | "escape" if law == 0 => calibration(tag, id, law, p, &first)?,
                _ => calibration(tag, id, law, p, &take()?)?,
            };
            for (j, name) in MENUS.iter().enumerate().take(menus) {
                let line = take()?;
                let fields = line.split(',').collect::<Vec<_>>();
                let (bits, commands) = match fields.as_slice() {
                    ["shift", "menu", h, l, m, mask, inner]
                        if tag == "shift"
                            && h.parse::<usize>()? == id
                            && l.parse::<usize>()? == law
                            && m == name =>
                    {
                        (*mask, *inner)
                    }
                    [kind, "menu", m, mask, inner]
                        if *kind == tag && tag != "shift" && m.parse::<usize>()? == j =>
                    {
                        (*mask, *inner)
                    }
                    [kind, "same", m, previous]
                        if *kind == tag
                            && tag != "shift"
                            && m.parse::<usize>()? == j
                            && previous.parse::<usize>()? < j =>
                    {
                        // References only point to previously checked menus of this law.
                        stats.reused += 12 * 2 * rules;
                        continue;
                    }
                    _ => return Err(format!("unexpected menu {line}").into()),
                };
                let menu = Menu::new(p, bits, commands)?;
                if j == 0 && (menu.mask != 0 || menu.inner != [b'-'; LIVE]) {
                    return Err("nonempty primitive menu".into());
                }
                if let Some(pilot) = &pilot {
                    menu.local(tag, pilot, &mut take, &mut stats)
                } else {
                    menu.regular(tag, &mut take, &mut stats)
                }
                .map_err(|e| format!("history {id} law {law} menu {j} {e}"))?;
            }
        }
        stats.histories += 1;
    }
    if stats.histories == 0 {
        return Err("empty input".into());
    }
    if let Some(count) = expected
        && count != stats.histories
    {
        return Err(format!("expected {count} histories, got {}", stats.histories).into());
    }
    Ok(stats)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let expected = match args.as_slice() {
        [] => None,
        [flag, n] if flag == "--expect" => Some(n.parse::<usize>()?),
        _ => return Err("usage: forward [--expect HISTORIES]".into()),
    };
    let stats = audit(io::stdin().lock(), expected)?;
    println!(
        "histories={} checked={} reused={} total={} max_error={:.12e}",
        stats.histories,
        stats.rows,
        stats.reused,
        stats.rows + stats.reused,
        stats.max_error
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const STALLED: &str =
        "-64.000000000,0.000000000,0.000000000,-64.000000000,0.000000000,0.000000000";

    #[test]
    fn repeated_falls_and_accumulated_drift() {
        let inner = [b'-'; LIVE];
        assert_eq!(
            forward(1., &inner, &[b'1'; LIVE], 64)[3..],
            [-6400., 0., 1.]
        );
        let row = b"2330001103003110031112122320011300021";
        let scores = forward(0.99, &inner, row, 64);
        assert!((scores[3] + 6305.444203764).abs() <= 5.5e-10);
    }

    #[test]
    fn the_skill_cannot_force_a_thirteenth_move() {
        let mut outer = [b'2'; LIVE];
        outer[36] = b'4';
        outer[0] = b'1';
        let inner = [b'0'; LIVE];
        assert_eq!(forward(1., &inner, &outer, 15)[3..], [-15., 0., 0.]);
        assert_eq!(forward(1., &inner, &outer, 16)[3..], [-115., 0., 1.]);
    }

    #[test]
    fn local_guard_checks_actions_even_when_the_mixed_score_is_unchanged() {
        let up = "0".repeat(LIVE);
        let left = "3".repeat(LIVE);
        let input = format!(
            "tail,pilot,800,0,0,8{}\ntail,menu,0,0,{}\n\
             tail,adaptive,0,96,{}{left},{STALLED}\n\
             tail,whole,{up},{STALLED}\ntail,guard,{up},{STALLED}\n",
            "0".repeat(LIVE - 1),
            "-".repeat(LIVE),
            "48,".repeat(LIVE),
        );
        rejected(&input, None, "local guard disagrees");
    }

    fn rejected(input: &str, expected: Option<usize>, why: &str) {
        let error = audit(input.as_bytes(), expected).unwrap_err().to_string();
        assert!(error.contains(why), "{error}");
    }

    #[test]
    fn reject_bad_scores_bad_fields_and_truncation() {
        let header = "refit,source,200,8,8,3,438,3504,1,2\nrefit,pilot,200,0,0,0\n";
        rejected(
            &format!("{header}refit,same,0,0\n"),
            None,
            "unexpected menu",
        );
        rejected(&header.replace(",1,2", ",1"), None, "source counts");
        rejected(&header.replace("200,0,0,0", "200,0,0,1"), None, "gate");
        let prefix = format!(
            "{header}refit,menu,0,0,{}\nrefit,row,0,96,0,0,{},\
             -64.000000000,0.000000000,0.000000000,-64.000000000,0.000000000",
            "-".repeat(LIVE),
            "3".repeat(LIVE)
        );
        rejected(&prefix, None, "unexpected record");
        for (suffix, why) in [
            ("0.000000000", "incomplete history"),
            ("0.00000000", "metric 5"),
            ("0,0", "unexpected record"),
            ("1.000000000", "metric 5"),
            ("NaN", "metric 5"),
        ] {
            rejected(&format!("{prefix},{suffix}"), None, why);
        }
        for (fields, why) in [
            ("1,96,0,0", "unexpected record"),
            ("0,96,0,1", "probe count"),
        ] {
            rejected(
                &format!("{},0", prefix.replace("0,96,0,0", fields)),
                None,
                why,
            );
        }
    }

    #[test]
    fn escape_requires_one_clean_exit_and_a_stalled_primitive() {
        let mut guard = [b'0'; LIVE];
        guard[..5].copy_from_slice(b"33040");
        let exits = format!("3333a{}", "0".repeat(LIVE - 5));
        let falls = format!("10222{}", "0".repeat(LIVE - 5));
        let setup = [b'0'; LIVE];
        let moved = escape_policy(guard, &[true; LIVE], &setup, &exits, &falls).unwrap();
        assert_eq!(&moved[..5], b"13043");
        assert!(escape_policy(guard, &[false; LIVE], &setup, &exits, &falls).is_err());
        assert!(
            escape_policy(guard, &[true; LIVE], &setup, &exits.to_uppercase(), &falls).is_err()
        );
    }

    #[test]
    fn escape_cannot_reuse_guard_after_an_equal_value_move() {
        // Left stays at reset. Up leaves it. Neither policy reaches the goal.
        let zeros = "0".repeat(RESET);
        let prefix = format!(
            "escape,pilot,1200,0,0,{zeros}8\nescape,menu,0,0,{}\n\
             escape,guard,0,96,{}48,{zeros}1,{zeros}2,{zeros}3,{STALLED}\n",
            "-".repeat(LIVE),
            "0,".repeat(RESET)
        );
        rejected(
            &prefix.replace(&format!("{zeros}2,"), &format!("{zeros}0,")),
            None,
            "missing calibration fall",
        );
        for (action, why) in [('3', "move disagrees"), ('0', "incomplete history")] {
            let input = format!("{prefix}escape,move,{zeros}{action},{STALLED}\n");
            rejected(&input, None, why);
        }
    }

    // Generate a complete history in which each menu reuses the same Guard policy.
    fn escape_history(id: usize, laws: [f64; 7]) -> String {
        let mut history = String::new();
        let zero = "0".repeat(LIVE);
        for (law, p) in laws.into_iter().enumerate() {
            let (errors, probes) = if p == 1. { (0, "0,") } else { (19, "4,") };
            history.push_str(&format!(
                "escape,pilot,{id},{law},{errors},{zero}\nescape,menu,0,0,{}\n",
                "-".repeat(LIVE)
            ));
            // Always choosing Up prevents falls outside reset. Both slips return to reset, but only Left avoids a fall.
            let slip = (1. - p) / 2.;
            let sum = |ratio: f64| slip * (1. - ratio.powi(64)) / (1. - ratio);
            let penalty = 99. * sum(2. * slip);
            let failure = sum(slip);
            let scores = [
                -64. - penalty / LIVE as f64,
                0.,
                failure / LIVE as f64,
                -64. - penalty,
                0.,
                failure,
            ]
            .map(|v| format!("{v:.9}"))
            .join(",");
            for offset in 0..12 {
                for cap in [96, 768] {
                    history.push_str(&format!(
                        "escape,guard,{offset},{cap},{}{zero},{zero},{zero},{scores}\n",
                        probes.repeat(LIVE)
                    ));
                }
            }
            history.push_str("escape,same,1,0\nescape,same,2,0\n");
        }
        history
    }

    #[test]
    fn check_implicit_counts_and_complete_history_boundaries() {
        let history = escape_history(1200, REFIT);
        let stats = audit(history.as_bytes(), Some(1)).unwrap();
        assert_eq!((stats.histories, stats.rows, stats.reused), (1, 168, 840));
        rejected(&history, Some(2), "expected 2 histories");
        rejected(&history.repeat(2), Some(2), "duplicate escape history");
    }

    #[test]
    fn gap_laws_apply_only_inside_the_two_panels() {
        for id in [1999, 2096, 2199, 2296] {
            assert_eq!(escape_laws(id), &REFIT);
        }
        let mut histories = escape_history(1800, REFIT);
        let probabilities = [88, 86, 85, 84, 83, 82, 80].map(|n| f64::from(n) / 100.);
        for id in [2000, 2095, 2200, 2295] {
            histories.push_str(&escape_history(id, probabilities));
        }
        let stats = audit(histories.as_bytes(), Some(5)).unwrap();
        assert_eq!((stats.rows, stats.reused), (840, 4200));
    }

    #[test]
    fn reject_wrong_laws_and_keep_the_deterministic_calibration_check() {
        rejected(&escape_history(2000, REFIT), None, "metric");
        rejected(&escape_history(1800, GAP), None, "invalid calibration");
    }
}
