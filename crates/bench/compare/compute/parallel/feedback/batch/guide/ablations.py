"""Rebuild the exploratory variants before the checked-index revision."""
# usage: python3 -BS ablations.py DEST [--arm LINKER]

import argparse
import subprocess
from pathlib import Path

from build import FLAGS, HERE, SUMS, export, sha

RECEIPTS = {
    "base": SUMS["base"],
    "both": "04e6c1b94b8d95364c1fcfc3ff45657c71fa42513ab76a71c222354f3906ee15",
    "plan": "cde4c2949ec9905cbca1c7b345e1c08d0004d37099949ca20a502f679c9cca0a",
    "finish": "ad9969fcda6b4acffc4525ae7398b34d19f34e8884d7d5da92d2042288abc636",
    "array": "8694c7ef66248cdfc76800b9c48df2c19ad9059a6bcc54d33f6de4a37bb13009",
}


def project(tree, arm):
    export(tree, "base")
    file = tree / "src/root/_posterior.rs"
    path = file.with_suffix("")
    original = file.read_text()

    def swap(a, b):
        nonlocal original
        if original.count(a) != 1:
            raise ValueError(a)
        original = original.replace(a, b)

    if arm != "base":
        swap(
            "#[cfg(test)]\nmod tests;",
            """mod guide;
use guide::Guide;
#[cfg(test)]
mod tests;""",
        )
        helper = (HERE / "guide.rs").read_text()
        helper = (
            helper[: helper.index("    pub fn bytes")]
            + "}\n\n"
            + helper[helper.index("#[inline]") : helper.index("// For arbitrary")]
        )
        helper = helper.replace("pub ", "pub(super) ")
        (path / "guide.rs").write_text(helper)
    if arm in {"plan", "both", "array"}:
        swap(
            """        for _ in 0..draws {
            let terminal = prior.select(pick(prior.total()))?;
            stops.push(Stop { terminal, end: 0 });
        }""",
            """        let dense = prior.len() >= 16 && draws / 2 >= prior.len();
        let mut seen = if dense {
            let mut visited=0u128;
            let ends = (0..prior.len()).map(|i| {
                visited += u128::from(prior.count(i).expect("known slot"));
                visited
            }).collect::<Vec<_>>();
            let guide = Guide::new(&ends);
            for _ in 0..draws {
                let r = pick(prior.total());
                let terminal = guide.select(&ends,r);
                stops.push(Stop { terminal, end: 0 });
            }
            vec![false; prior.len()]
        } else {
            for _ in 0..draws {
                let terminal = prior.select(pick(prior.total()))?;
                stops.push(Stop { terminal, end: 0 });
            }
            Vec::new()
        };""",
        )
        swap(
            """                pool.remove(list.terminal)?;""",
            """                if let Some(flag) = seen.get_mut(list.terminal) && std::mem::replace(flag,true) {continue;}
                pool.remove(list.terminal)?;""",
        )
    if arm in {"finish", "both", "array"}:
        swap(
            """        let mut prefix = Prefix {
            accepted: Vec::with_capacity(self.slots.len()),
            total: self.upper,
        };""",
            """        let mut sum=0u128;
        let accepted=self.counts.iter().zip(multipliers).map(|(&p,&m)| {
            sum+=u128::from(p)*u128::from(m-self.lo);
            sum
        }).collect::<Vec<_>>();
        let d=accepted.len();
        let lookups=self.stops.len().saturating_mul(1+d.ilog2() as usize);
        let guide = (sum>0 && d>=16 && lookups > 8*d).then(|| Guide::new(&accepted));
        let mut prefix = Prefix { accepted,guide,seen:0,total: self.upper };""",
        )
        swap("prefix.accepted.len() < list.end", "prefix.seen < list.end")
        swap(
            "    accepted: Vec<u128>,\n",
            """    accepted: Vec<u128>,
    guide:Option<Guide>,
    seen:usize,
""",
        )
        original = original.replace(
            "prefix.add(p, m, self.lo, self.hi)", "prefix.add(p, m, self.hi)"
        )
        swap(
            "fn add(&mut self, count: u64, m: u64, lo: u64, hi: u64)",
            "fn add(&mut self, count: u64, m: u64, hi: u64)",
        )
        swap(
            """        let earlier = self.accepted.last().copied().unwrap_or(0);
        self.accepted.push(earlier + p * u128::from(m - lo));""",
            """        self.seen+=1;""",
        )
        swap(
            "let mass = *self.accepted.last()?;",
            "let mass = *self.accepted.get(self.seen.checked_sub(1)?)?;",
        )
        swap(
            "self.accepted.partition_point(|&end| end <= digit)",
            "match &self.guide {Some(table)=>table.select(&self.accepted,digit), None=>self.accepted[..self.seen].partition_point(|&end|end<=digit)}",
        )
    if arm == "array":
        swap("let guide = Guide::new(&ends);", "")
        swap("guide.select(&ends,r)", "ends.partition_point(|&end|end<=r)")

    if arm != "base":
        file.write_text(original)
        subprocess.run(
            [
                "rustfmt",
                "--edition",
                "2024",
                "--config",
                "skip_children=true",
                file,
                path / "guide.rs",
            ],
            check=True,
        )
    receipt = tree / "lib.sha256"
    receipt.write_text(
        "".join(
            f"{sha(p)}  {p.relative_to(tree)}\n"
            for p in sorted((tree / "src").rglob("*.rs"), key=Path.as_posix)
        )
    )
    if sha(receipt) != RECEIPTS[arm]:
        raise ValueError(f"changed pilot source for {arm}")


def build(out, linker):
    out.mkdir()
    flags = ["rustc", *FLAGS]
    if linker:
        flags.extend(
            [
                "--target",
                "aarch64-unknown-linux-gnu",
                f"-Clinker={linker.resolve()}",
                "-Clinker-flavor=gcc",
            ]
        )
    extern = []
    for arm in RECEIPTS:
        tree = out / arm
        project(tree, arm)
        lib = out / f"lib{arm}.rlib"
        subprocess.run(
            [
                *flags,
                "--cfg",
                'feature="search"',
                "--crate-name",
                "arbolearn",
                "--crate-type",
                "rlib",
                f"-Cmetadata={arm}",
                tree / "src/lib.rs",
                "-o",
                lib,
            ],
            check=True,
        )
        extern.extend(["--extern", f"{arm}={lib}"])
    worker = out / "pair.rs"
    code = (HERE / "pair.rs").read_text().replace("mod boundary;\n", "")
    worker.write_text(
        code[: code.index("    if std::env::args()")]
        + code[code.index("    let rounds =") :]
    )
    if (
        sha(worker)
        != "364325b9b6c070faf66d9e63176546b15b7e80618953bd574f85f826f4a716d1"
    ):
        raise ValueError("changed pilot worker")
    subprocess.run(
        [*flags, "--cfg", "development", *extern, worker, "-o", out / "pair"],
        check=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--arm", type=Path)
    args = cli.parse_args()
    build(args.out.resolve(), args.arm)
