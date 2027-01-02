//! Serialize canonical values only after the timed services have finished.
use super::{Result, Root, Rule, Snapshot, model::Rows};
use std::{
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

fn file(name: &str) -> Result<BufWriter<File>> {
    Ok(BufWriter::with_capacity(65536, File::create_new(name)?))
}

fn write_graph(g: &Rows) -> Result<()> {
    let mut f = file("input.bin")?;
    for n in [
        g.levels.len() - 1,
        g.states.len(),
        g.actions.len(),
        g.outcomes.len(),
    ]
    .iter()
    .chain(&g.levels)
    {
        f.write_all(&(*n as u64).to_le_bytes())?;
    }
    for &(v, m, t, a) in &g.states {
        for x in [v, m, t] {
            f.write_all(&x.to_le_bytes())?;
        }
        f.write_all(&(a as u64).to_le_bytes())?;
    }
    for &(p, e) in &g.actions {
        f.write_all(&p.to_le_bytes())?;
        f.write_all(&(e as u64).to_le_bytes())?;
    }
    for &(w, r, d, j) in &g.outcomes {
        for x in [w, r, d] {
            f.write_all(&x.to_le_bytes())?;
        }
        f.write_all(&(j as u64).to_le_bytes())?;
    }
    Ok(f.flush()?)
}

pub fn emit(g: &Rows, rules: &[Rule], roots: &[Root], snap: &Snapshot) -> Result<()> {
    let t = Instant::now();
    write_graph(g)?;
    let input = t.elapsed().as_nanos();
    let t = Instant::now();
    for (rule, part) in rules
        .iter()
        .zip(roots.chunks_exact(roots.len() / rules.len()))
    {
        let mut f = file(&format!("{}.root", rule.name()))?;
        for x in part {
            f.write_all(&x.value.to_le_bytes())?;
            f.write_all(&x.best.to_le_bytes())?;
            f.write_all(&x.mode.to_le_bytes())?;
        }
        f.flush()?;
    }
    let root = t.elapsed().as_nanos();
    let t = Instant::now();
    match snap {
        Snapshot::Reports(rows) => {
            for (rule, row) in rules.iter().zip(rows) {
                let mut f = file(&format!("{}.full", rule.name()))?;
                for y in [&row.values, &row.q, &row.policy] {
                    for x in y {
                        f.write_all(&x.to_le_bytes())?;
                    }
                }
                for y in [&row.best, &row.mode] {
                    for x in y {
                        f.write_all(&(*x as i64).to_le_bytes())?;
                    }
                }
                f.flush()?;
            }
        }
        Snapshot::Direct(values, slots) => {
            let mut f = file("direct.full")?;
            for (&v, &a) in values.iter().zip(slots) {
                f.write_all(&v.to_le_bytes())?;
                f.write_all(&(a as u64).to_le_bytes())?;
            }
            f.flush()?;
        }
    }
    println!("write\t{input}\t{root}\t{}", t.elapsed().as_nanos());
    Ok(())
}
