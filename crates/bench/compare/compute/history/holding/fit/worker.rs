//! A single sequential CPU worker with disjoint planning and learning requests.
mod fit;
mod rows;
#[cfg(test)]
mod tests;

use fit::{Learner, MAIN, MODES, TIMES};
use rows::{BIAS, Bank, Case, Row, Scores, direct, query};
use std::{
    fmt::Write,
    hint::black_box,
    io::{self, Read},
    time::Instant,
};

fn record(output: &mut String, scores: &Scores, order: &rows::Order) {
    let now = Instant::now();
    let bits = black_box(query(black_box(scores), order));
    write!(output, " {} {bits} ", now.elapsed().as_nanos()).unwrap();
    for x in scores {
        write!(output, "{:016x}", x.to_bits()).unwrap();
    }
    output.push('\n')
}

fn training(output: &mut String, c: &Case<'_>, bank: &Bank, code: usize, rate: usize) {
    let arm = MODES[code];
    let stops: &[usize] = if code < 4 { &TIMES } else { &MAIN };
    let mut marks = [0_u8; 1153];
    for (k, &t) in stops.iter().enumerate() {
        for j in 0..9 {
            marks[t / 3 + j * (t / 12)] |= 1 << k
        }
    }
    let mut sums = [[0.; BIAS + 4]; 8];
    let mut steps = [0; 8];
    let mut times = [0; 8];
    let mut work = 0;
    let mut clock = Instant::now();
    let mut learner = Learner::new(c.initial, code, rate);
    for (t, &mask) in marks
        .iter()
        .enumerate()
        .take(*stops.last().unwrap() + 1)
        .skip(1)
    {
        learner.update(c, bank, t);
        if mask == 0 {
            continue;
        }
        work += clock.elapsed().as_nanos();
        for (k, &stop) in stops.iter().enumerate() {
            if mask & (1 << k) == 0 {
                continue;
            }
            let now = Instant::now();
            learner.add(&mut sums[k]);
            black_box(&sums[k]);
            times[k] += now.elapsed().as_nanos();
            steps[k] += 1;
            if t != stop {
                continue;
            }
            assert_eq!(steps[k], 9);
            for (label, extra, mean) in [('L', 0, None), ('U', times[k], Some(&sums[k]))] {
                let now = Instant::now();
                let values = black_box(learner.export(c, mean));
                let elapsed = now.elapsed().as_nanos();
                write!(
                    output,
                    "Q {arm} {rate} {t} {label} {work} {extra} {elapsed} {} {} {}",
                    learner.clipped, learner.low, learner.high
                )
                .unwrap();
                record(output, &values, &c.order);
            }
        }
        clock = Instant::now();
    }
}

fn main() {
    let phase = std::env::args().nth(1).unwrap();
    assert!(matches!(phase.as_str(), "plan" | "fit"));
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes).unwrap();
    let mut data = &bytes[..];
    while !data.is_empty() {
        let c = Case::read(&mut data);
        let now = Instant::now();
        let bank = black_box(Row::build(&c));
        let time = now.elapsed().as_nanos();
        if phase == "plan" {
            let now = Instant::now();
            let (chosen, passes, error, _) = black_box(direct(&bank, &c.order));
            let solve = now.elapsed().as_nanos();
            let now = Instant::now();
            let bits = black_box(chosen)
                .into_iter()
                .enumerate()
                .fold(0, |v, (i, x)| v | (x << (2 * i)));
            let check = black_box(bits);
            let ask = now.elapsed().as_nanos();
            println!(
                "P {} {} {time} {solve} {ask} {passes} {error} {check}",
                c.index, c.n
            );
        } else {
            let mut output = format!("T {} {} {time}\n", c.index, c.n);
            let total = MODES.len() * 3;
            for j in 0..total {
                let i = (7 * c.index + j) % total;
                training(&mut output, &c, &bank, i / 3, i % 3)
            }
            print!("{output}");
        }
    }
}
