"""Build the measured sources in isolation. Leave all earlier modules unchanged."""

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WAIT = HERE.parent / "wait"
sys.path.insert(0, str(WAIT))
from prepare import OLD, PATHS, RISK, edit, prior, require
from prepare import SELECT as TUNING

SELECT = dict(TUNING)

BLIND = {"blind1": 1024, "blind2": 1024}
STUDIES = (*OLD, "wait")


def inventory():
    files = [
        HERE / f
        for f in (
            "protocol.md",
            "commitments.tsv",
            "assemble.py",
            "flip.rs",
            "audit.rs",
            "trial.rs",
            "audit.py",
            "compare.py",
            "review.py",
            "tests/test_flip.py",
            "tests/sensitivity.rs",
        )
    ]
    files += [
        PATHS / f
        for f in ("analysis.py", "run.py", "main.rs", "model.rs", "tests/planner.rs")
    ]
    files += [WAIT / f for f in ("allocate.rs", "prepare.py", "trial.rs")]
    files += [RISK / f for f in ("task.rs", "score.rs", "forward.rs")]
    files += [RISK / d / "seeds.tsv" for d in STUDIES]
    files += [prior.ROOT / "src" / f for f in prior.RNG]
    return "".join(
        f"{prior.digest(f.read_bytes())}  {f.relative_to(prior.ROOT).as_posix()}\n"
        for f in sorted(files)
    )


def seeds(path, phases):
    used = {
        int(row.split()[1]) >> 18
        for d in STUDIES
        for row in (RISK / d / "seeds.tsv").read_text().splitlines()
    }
    seals = dict(
        line.split() for line in (HERE / "commitments.tsv").read_text().splitlines()
    )
    keys = {}
    for row in path.read_bytes().splitlines(keepends=True):
        label, num = row.decode().split()
        seed = int(num)
        require(
            label not in keys and seals.get(label) == prior.digest(row),
            "seed commitment",
        )
        require(0 <= seed < 2**64 and seed >> 18 not in used, "seed overlap")
        keys[label] = seed
        used.add(seed >> 18)
    require(keys.keys() == phases.keys(), "phase count")
    return keys


def planner():
    src = (PATHS / "model.rs").read_text() + (WAIT / "allocate.rs").read_text()
    # Hook the new priority between the two existing reservation rules and the ordinary fallback.
    pairs = [
        ("hits: usize,", "hits: usize, last_fall: Option<u8>,"),
        (
            "let j = usize::from(x & 63);",
            "if x>=64 { self.last_fall = Some(x); } let j = usize::from(x & 63);",
        ),
        ("pub raw: Vec<usize>,", "pub continuation: Vec<f64>, pub raw: Vec<usize>,"),
        (
            "for _ in 0..64 {\n        for (slot, row)",
            "for h in 0..64 { if h == 63 { plan.continuation = v.clone(); } for (slot, row)",
        ),
        ("pub probes: usize,", "pub probes: usize, pub meter: Meter,"),
        (
            "mode: Schedule,\n    mut draw:",
            "schedule: (Schedule, Rule),\n    mut draw:",
        ),
        (
            "let mut base = Plan::default();",
            "let (mode,rule)=schedule; let mut base = Plan::default();",
        ),
        (
            "let mut probes = 0;",
            "let mut probes = 0; let mut local=Recheck::new(rule,p,&base.continuation,&w);",
        ),
        (
            "let priority = |i: usize| {",
            "local.update(&rows,&trace,if mode==Occupied { 6*p } else { 0 }); let priority = |i: usize| {",
        ),
        (
            "} else if w[i] > 0. {\n                (1,",
            "} else if local.scores[i]>0. { (1,-local.scores[i],t) } else if w[i] > 0. { (2,",
        ),
        ("(2 + u8::from(good", "(3 + u8::from(good"),
        (
            "probes += usize::from(urgent[i]);",
            "probes += usize::from(urgent[i]); local.meter.assignments += usize::from(!urgent[i] && local.scores[i]>0.);",
        ),
        ("        probes,\n", "        probes, meter: local.meter,\n"),
    ]
    for a, b in pairs:
        src = edit(src, a, b)
    return src + (HERE / "flip.rs").read_text()


def build(tmp, tests=False):
    (tmp / "rng").mkdir()
    (tmp / "tests").mkdir()
    shutil.copyfile(HERE / "tests/sensitivity.rs", tmp / "tests/sensitivity.rs")
    for f in prior.RNG:
        shutil.copyfile(prior.ROOT / "src" / f, tmp / f)
    for src in (RISK / "score.rs", PATHS / "tests/planner.rs", HERE / "audit.rs"):
        shutil.copyfile(src, tmp / src.name)
    task = (RISK / "task.rs").read_text()
    task = edit(
        task,
        "if a == 1 && s >= 15 { self.level } else { 0. }",
        "if a==1 && (if self.level<0. {s==0 || s>=16} else {s>=15}) {self.level.abs()} else {0.}",
    )
    task = edit(
        task,
        "let slip = (1. - self.level) / 2.;",
        "let level=if self.level<0. && s/12<2 {0.84} else {self.level.abs()}; let slip=(1.-level)/2.;",
    )
    (tmp / "task.rs").write_text(edit(task, "[(a, self.level),", "[(a, level),"))
    fwd = edit((RISK / "forward.rs").read_text(), "fn forward(", "pub fn forward(")
    fwd = edit(
        fwd,
        "if s < 15 { 0. } else { p }",
        "if p<0.&&matches!(s,0|16|17) {-p} else if p>0.&&s>=15 {p} else {0.}",
    )
    (tmp / "forward.rs").write_text(
        edit(
            fwd,
            "for turn in [-1, 0, 1] {",
            "let p=if p<0. && s<24 {0.84} else {p.abs()}; for turn in [-1, 0, 1] {",
        )
    )
    prefix = (PATHS / "main.rs").read_text().split("fn measure(")[0]
    prefix = edit(prefix, "mod model;", "mod audit; #[allow(dead_code)] mod model;")
    prefix = edit(prefix, "Plan, fit, route", "Plan, route")
    prefix = edit(
        prefix,
        "fn bank(i: usize, seed: u64)",
        "fn bank(i: usize, seed: u64, width: usize)",
    )
    prefix = edit(
        prefix,
        "match i % 5 {",
        "match i % width { b @ (5|6)=>{let mut law=Law::draw(if b==5{3}else{1},&mut r);law.level = -law.level;law},",
    )
    runner = (WAIT / "trial.rs").read_text().split("fn main() {")[1]
    runner = edit(runner, "{ 5 } else { 6 }", "{ 5 } else { 7 }")
    runner = edit(runner, "&args[3], width);", '&args[3], width, args[4]=="replay");')
    (tmp / "main.rs").write_text(
        prefix + (HERE / "trial.rs").read_text() + "\nfn main() {" + runner
    )
    (tmp / "model.rs").write_text(planner())
    exe = tmp / "trial"
    opts = ["--test"] if tests else ["-Copt-level=3", "-Ccodegen-units=1"]
    subprocess.run(
        ["rustc", "--edition=2024", "-Dwarnings", *opts, tmp / "main.rs", "-o", exe],
        check=True,
    )
    return exe
