//! Retrospective proposal audit. Preserve the original menu, priors,
//! critic and search budget in both arms. Neither arm consults regret.

use super::{Fit, GAMMA, Mean, Result, TASKS, Task, Write, base, io, proposals, run};

#[test]
#[ignore = "retrospective decomposition of the archived Draw16 roots"]
fn draw_attribution_panel() -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "draw_attr,block,task,stream,offset,seed,radius,menu,prefix,full,visited,prefix_rows,rows,true_prefix,true_full,true_visited,true_prefix_rows,true_rows,truth,model,forecast,..."
    )?;
    for block in 0..2 {
        for (id, task) in TASKS.into_iter().enumerate() {
            for stream in 0..32 {
                let start = base(block, id, stream);
                let fit = Fit::new(task, start)?;
                for offset in 0..128 {
                    let seed = start + 1024 + offset;
                    let t = task.trial(seed)?;
                    let mask = fit.menu.candidate_mask(&t.forecast)?.collect::<Vec<_>>();
                    let bits = super::bits(&mask);
                    let original = proposals(&fit, &t, &mask, false)?;
                    let corrected = proposals(&fit, &t, &mask, true)?;
                    write!(
                        out,
                        "draw_attr,{block},{task:?},{stream},{offset},{seed},{},{bits}",
                        fit.menu.radius()
                    )?;
                    for row in [original, corrected] {
                        write!(
                            out,
                            ",{},{},{},{},{}",
                            row.prefix.action,
                            row.full.action,
                            row.visited,
                            row.prefix.rows,
                            row.full.rows
                        )?;
                    }
                    // Evaluate *every* legal action, including excluded and
                    // unvisited alternatives, only after the two searches.
                    let values = t.fitted_values()?;
                    assert_eq!(t.truth.len(), mask.len());
                    for (a, (y, initial)) in t.truth.iter().zip(&t.forecast).enumerate() {
                        let model = t.fitted.action_value(t.root, a, GAMMA, values)?;
                        write!(out, ",{y},{model},{initial}")?;
                    }
                    writeln!(out)?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

#[test]
fn draw_attribution_preserves_the_original_search() -> Result<()> {
    for (id, task, stream, offset) in [
        (0, Task::Lake, 0, 4),
        (1, Task::Cliff, 16, 56),
        (2, Task::Contracts, 12, 27),
    ] {
        let start = base(0, id, stream);
        let fit = Fit::new(task, start)?;
        let seed = start + 1024 + offset;
        let t = task.trial(seed)?;
        let earlier = run(Mean::Exact, &fit, task, &t, seed)?;
        let mask = fit.menu.candidate_mask(&t.forecast)?.collect::<Vec<_>>();
        let current = proposals(&fit, &t, &mask, false)?;
        assert_eq!(current.prefix, earlier.prefix);
        assert_eq!(current.full, earlier.full);
        assert_eq!(current.visited == 0, earlier.width == 1);
    }
    Ok(())
}
