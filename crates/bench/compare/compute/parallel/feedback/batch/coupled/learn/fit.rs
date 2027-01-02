//! Train from plan-limited slices or evaluate serialized weights in a separate invocation.
//! usage: fit train|score DIRECTORY PANEL... < JOBS
#[path = "../edge.rs"]
mod edge;
mod round;
mod trainer;

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;
use trainer::{Job, Method, Model};

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap();
    let out = PathBuf::from(args.next().unwrap());
    assert!(out.is_dir() && matches!(mode.as_str(), "train" | "score"));
    let menus: Vec<_> = args
        .flat_map(|s| trainer::load(&PathBuf::from(s)))
        .collect();
    assert!(!menus.is_empty());
    let mut log = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let fields: Vec<_> = line.split_ascii_whitespace().collect();
        let [tag, method, beta, rate, seed] = fields[..] else {
            panic!("expected five fields")
        };
        let id: usize = tag.parse().unwrap();
        let job = Job {
            method: Method::parse(method),
            beta: beta.parse().unwrap(),
            rate: rate.parse().unwrap(),
            seed: seed.parse().unwrap(),
        };
        let path = out.join(format!("{id}.bin"));
        if mode == "train" {
            let start = Instant::now();
            let (model, cost) = trainer::fit(&job, &menus);
            let elapsed = start.elapsed().as_nanos();
            model.save(&path);
            writeln!(log, "{id} {} {elapsed}", cost.row()).unwrap();
        } else {
            let model = Model::read(&job, &path);
            for (index, menu) in menus.iter().enumerate() {
                let row = trainer::evaluate(&model, menu, job.beta);
                writeln!(
                    log,
                    "{id} {index} {} {} {} {:.17e} {:.17e} {:.17e} {:.17e} {} {} {}",
                    menu.group,
                    menu.game,
                    menu.phase,
                    row.kl,
                    row.variation,
                    row.expected,
                    row.regret,
                    row.action,
                    u8::from(row.same),
                    u8::from(row.best)
                )
                .unwrap();
            }
        }
        log.flush().unwrap();
    }
}
