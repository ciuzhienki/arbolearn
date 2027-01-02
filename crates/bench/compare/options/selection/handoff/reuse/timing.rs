//! Alternate the two implementations on the same complete, fixed-length menu validation.

use super::{
    Combined, Cost, Demonstration, Menu, Result, Study, Target, Test, distinct, run,
    validation_seed,
};
use std::{hint::black_box, time::Instant};

const ROUNDS: usize = 32;
const REPEATS: usize = 6;

fn timed(test: &Test<'_>, task: &impl Target, block: u64, shared: bool) -> Result<(Cost, u128)> {
    let mut calls = Cost::default();
    let start = Instant::now();
    for j in 0..ROUNDS {
        let (players, cost) = test.evaluate(task, validation_seed(block, j), shared)?;
        black_box(players);
        calls.steps += cost.steps;
        calls.decisions += cost.decisions;
    }
    Ok((calls, start.elapsed().as_nanos()))
}

pub(in super::super::super) fn trial(
    name: &str,
    block: u64,
    task: &impl Target,
    paths: &[Demonstration<usize>],
) -> Result<()> {
    let menu = Menu::fit(paths)?;
    if menu.width() == 0 {
        return Ok(());
    }
    let route = distinct(&menu, paths)?;
    let pair = route
        .as_ref()
        .map(|k| Combined::new(&menu.o, k))
        .transpose()?;
    for expanded in [false, true] {
        if expanded && pair.is_none() {
            continue;
        }
        let test = Test {
            menu: &menu,
            pair: pair.clone(),
            expanded,
        };
        // Verify every trajectory and warm both paths before timing.
        let mut raw = 0;
        let mut forked = 0;
        for j in 0..ROUNDS {
            let draw = test.draw(task, validation_seed(block, j))?;
            raw += draw.separate.steps;
            forked += draw.paid.steps;
        }
        let group = if expanded { "h" } else { "c" };
        let size = test.legal().into_iter().filter(|active| *active).count();
        for i in 0..REPEATS {
            let first = (block + i as u64).is_multiple_of(2);
            let a = timed(&test, task, block, first)?;
            let b = timed(&test, task, block, !first)?;
            let ((separate, ns), (shared, share_ns)) = if first { (b, a) } else { (a, b) };
            assert_eq!((separate.steps, shared.steps), (raw, forked));
            println!(
                "{name},{block},{group},{size},{ROUNDS},{i},{first},{raw},{forked},{},{},{ns},{share_ns}",
                separate.decisions, shared.decisions
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CPU"]
fn compare() -> Result<()> {
    println!(
        "\ntask,block,menu,size,rounds,index,shared_first,steps,paid,decisions,calls,ns,share_ns"
    );
    run(1257..=1320, Study::Timing)
}
