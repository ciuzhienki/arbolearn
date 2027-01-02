"""Stage the narrow projection diagnostics on the checked development sources."""
# usage: python3 -BS projection.py DEST

import argparse
from pathlib import Path

from build import HERE, prepare

EXPOSE = """
impl Mlp {
    pub(crate) fn projection_layers(&self, x: Tensor<2>) -> Result<[Tensor<2>;2],Error> {
        let reference = forward(self,x.clone())?;
        let hidden = dense::relu(&self.hidden, x, self.reduce);
        let output = dense::linear(&self.output, hidden.clone(), self.reduce);
        let raw = read(reference)?;
        let exposed = read(output.clone())?;
        assert_eq!(raw.len(), exposed.len());
        assert!(raw.iter().zip(&exposed).all(|(a,b)| a.to_bits()==b.to_bits()));
        Ok([hidden,output])
    }
}
"""

PROBE = """
        if let Some(Some(block)) = successors.first() {
            super::Batch::probe_projection(
                initial.target(),
                &inputs[..interval.min(inputs.len())],
                block, device,
            )?;
        }
"""


def instrument(out):
    prepare(out, "narrow")
    package = out / "crates/burn"
    q = package / "bench/q_control"
    graph = q / "graph.rs"
    source = graph.read_text()
    mark = "        let make = || -> Result<Training, Error> {"
    if source.count(mark) != 1:
        raise ValueError("changed recording")
    graph.write_text(source.replace(mark, PROBE + mark))
    with (package / "src/_network.rs").open("a") as network:
        network.write(EXPOSE)
    with (q / "joint.rs").open("a") as module:
        module.write("\n" + (HERE / "projection.rs").read_text())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    instrument(cli.parse_args().out.resolve())
