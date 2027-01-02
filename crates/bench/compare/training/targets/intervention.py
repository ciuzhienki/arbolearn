"""Replace a shared projection with isolated per-step controls in a private tree."""
# usage: python3 -BS intervention.py DEST

import argparse
from pathlib import Path

from build import prepare

FIELDS = """    _successors: Vec<Option<Tensor<2>>>,
    _probe_inputs: Vec<Option<Tensor<2>>>,"""

ISOLATE = """
        let pad = match std::env::var("PROJECTION_CONTROL").as_deref() {
            Ok("short") => false,
            Ok("tall") => true,
            _ => return Err(Error::Output),
        };
        let isolated = inputs
            .iter()
            .enumerate()
            .map(|(i, step)| {
                let joint = successors[i / interval].as_ref().ok_or(Error::Output)?;
                let data = step.data.single().ok_or(Error::Dimensions)?;
                data.control_input(joint, device, pad)
            })
            .collect::<Result<Vec<_>, _>>()?;
        eprintln!("control {} {}", if pad { "tall" } else { "short" }, isolated.len());
"""

INPUTS = """
    pub(in crate::dqn) fn control_input(
        &self,
        joined: &Tensor<2>,
        device: &Device,
        pad: bool,
    ) -> Result<Option<Tensor<2>>, Error> {
        use crate::_network::{matrix, read};
        let Some(live) = &self.successors else {
            return Ok(None);
        };
        let [total, width] = joined.dims();
        let [rows, cols] = live.next.dims();
        assert_eq!(cols, width);
        assert!(rows > 0 && total > rows);
        let mut original = read(live.next.clone())?;
        assert_eq!(original.len(), rows * width);
        if pad {
            original.resize(total * width, 0.);
        }
        let copy = matrix(original.clone(), width, device);
        let actual = read(copy.clone())?;
        assert_eq!(actual.len(), original.len());
        assert!(actual.iter().zip(original).all(|(a,b)| a.to_bits()==b.to_bits()));
        Ok(Some(copy))
    }
"""


def alter(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


def instrument(out):
    prepare(out, "narrow")
    q = out / "crates/burn/bench/q_control"
    graph = q / "graph.rs"
    src = alter(graph.read_text(), FIELDS.splitlines()[0], FIELDS)
    mark = "        let make = || -> Result<Training, Error> {"
    src = alter(src, mark, ISOLATE + mark)
    src = alter(src, "&successors[_i / interval]", "&isolated[_i]")
    mark = "            _successors: successors,"
    src = alter(src, mark, mark + "\n            _probe_inputs: isolated,")
    graph.write_text(src)
    block = q / "joint.rs"
    src = alter(block.read_text(), "impl Batch {", "impl Batch {" + INPUTS)
    src = alter(src, "if step == 0 || copied {", "{")
    block.write_text(src)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    instrument(cli.parse_args().out.resolve())
