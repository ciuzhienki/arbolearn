"""Use the earlier cross-builder with a private one-visit intervention."""

import argparse
import importlib.util
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]

PAIR = """        if node != self.root && crate::quotients::active()==crate::quotients::Method::Mode
            && let Some(edge)=crate::quotients::pick(crate::quotients::Method::Mode,&[a,b],None,0.,scale) {
            return u32::try_from(edge).ok();
        }
"""
WIDE = """        let method=crate::quotients::active();
        if !at_root && method!=crate::quotients::Method::Tracking {
            assert!(k==1 && self.config.interior==Interior::Tracking);
            let edges=&scratch.completed;
            let next=scratch.untouched.first().copied();
            let chosen=crate::quotients::pick(method,&edges.touched,next,edges.q_unvisited,edges.scale);
            if let Some(edge)=chosen {
                out.push((u32::try_from(edge).unwrap(),1));
                self.buffers.allocation = Some(scratch);
                return;
            }
        }
"""


def instrument(work, source):
    src = work / "src"
    shutil.copytree(source / "src", src)
    shutil.copyfile(HERE / "quotients.rs", src / "quotients.rs")
    with (src / "lib.rs").open("a") as output:
        output.write("\npub mod quotients;\n")
    code = src / "search/_route/_tracker.rs"
    text = code.read_text()
    for key, hook in (
        ("        u32::try_from(track_pair(a, b, scale)).ok()", PAIR),
        (
            "        track_improved_wide(\n            &mut self.buffers.waterfill,",
            WIDE,
        ),
    ):
        if text.count(key) != 1:
            raise ValueError("allocator changed")
        text = text.replace(key, hook + key)
    code.write_text(text)


def compile_worker(work, arm, check):
    spec = importlib.util.spec_from_file_location(
        "private_build", HERE.parent / "agreement/build.py"
    )
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    builder.HERE = HERE
    builder.patched = instrument
    return builder.build(work, ROOT, arm=arm, check=check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    flags = cli.add_mutually_exclusive_group()
    flags.add_argument("--arm", action="store_true")
    flags.add_argument("--check", action="store_true")
    a = cli.parse_args()
    compile_worker(a.work, a.arm, a.check)
