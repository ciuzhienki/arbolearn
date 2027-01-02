//! Write one development graph for the independent rational check.
#[allow(dead_code)]
mod model;
#[path = "../factor/packed.rs"]
#[allow(dead_code)]
mod packed;

use model::{Model, Spec, Variant};
use std::io::{self, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let id = std::env::args()
        .nth(1)
        .ok_or("missing example")?
        .parse::<usize>()?;
    let &(roots, width, horizon) = [(1, 65, 1), (3, 257, 8), (7, 65, 4)]
        .get(id / 4)
        .ok_or("unknown example")?;
    let variant = [
        Variant::Base,
        Variant::Shift,
        Variant::Mirror,
        Variant::Split,
    ][id % 4];
    let g = Model::new(Spec {
        roots,
        width,
        horizon,
        seed: 0x1357_2468_1234_abcd,
        variant,
    })?
    .rows();
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "{} {} {} {}",
        g.levels.len() - 1,
        g.states.len(),
        g.actions.len(),
        g.outcomes.len()
    )?;
    for i in g.levels {
        write!(out, "{i} ")?;
    }
    writeln!(out)?;
    for (v, m, t, a) in g.states {
        writeln!(out, "{v} {m} {t} {a}")?;
    }
    for (p, e) in g.actions {
        writeln!(out, "{p} {e}")?;
    }
    for (w, r, d, j) in g.outcomes {
        writeln!(out, "{w} {r} {d} {j}")?;
    }
    Ok(out.flush()?)
}
