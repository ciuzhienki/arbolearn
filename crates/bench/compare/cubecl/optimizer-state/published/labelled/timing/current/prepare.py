"""Install an observation-only test on a disposable copy of the current sources."""

import argparse
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[8]
# This run exercises the current public crate. The historical staging test checks the pre-rename lock and fixture digests in a separate source copy.
LOCK = "79f9e463bbf65fa64dbf9c4b0ac903ffa9cacbc1da361c18575ba0fe710949db"
FIXTURE = "fc4a407df09179918ae0f09ed8003a0b465f739403b8da3ef966e6889ef08723"
OBSERVER = "74120ae1e885399dcefe6a763e7a540cc8eab2567dab7c11d3f609456777f41d"
CRATES = {
    "": (),
    "envs": ("examples", "tests"),
    "validation": ("examples", "tests"),
    "bench": ("compare/representation",),
    "device": ("bench", "examples", "tests"),
    "device/python": (),
    "burn": ("bench", "examples", "tests"),
}

# Preserve the exact observer used for the A16 run, including checkpoint I/O.
RUN = """
    let mut checks = Vec::new();
    let mut window = student.cuda_window(data, 8)?;
    for i in 1..=34 {
        losses.extend(window.update(&[0, 1, 2, 3], &[spec.rate; 32])?);
        assert_eq!(window.step(), i * 32 + 1);
        assert_eq!(window.step(), losses.len());
        if matches!(i, 1 | 4 | 34) {
            checks.push(snapshot(window.learner(), &spec, losses.len(), Some(window.step()))?);
        }
    }
    drop(window);
    let state = student.checkpoint()?.to_bytes()?;
    let init = Mlp::new(d,h,c,&device,seed + 1000)?;
    let mut restored = Student::with_heads(init, &device, &spec.heads()?, spec.rate)?;
    restored.restore(&crate::Checkpoint::from_bytes(state)?)?;
    losses.push(restored.update_prepared(prefix)?);
    checks.push(snapshot(&restored, &spec, losses.len(), None)?);
    let file = fs::File::create_new(env::var_os("MCTS_REPORT").ok_or("missing report")?)?;
    serde_json::to_writer(file, &json!({
        "case":case, "seed":seed, "mode":mode, "shape":shape, "rate":spec.rate,
        "checks":checks,"losses":losses,"peak_kib":rss()?,"gpu_mib":device_memory()
    }))?;
    Ok(())
}
"""


def observer():
    # Share the old worker's data, prefix, and snapshot code. Discard its session selection and timing loop. Install no experimental implementations.
    source = (HERE.parent / "probe.rs").read_text()
    prefix = source[: source.index("    let once = match mode.as_str()")]
    prefix = prefix.replace(", Session,", ",").replace("    time::Instant,\n", "")
    begin = source.index("    let [batch, d, h, c] = shape;")
    end = source.index('    if mode == "ordinary" {')
    return (
        prefix + '    assert_eq!(mode, "window");\n' + source[begin:end] + RUN
    ).encode()


def check_sources():
    code = observer()
    for data, digest in (
        (code, OBSERVER),
        ((ROOT / "burn/bench/supervised/fixture.rs").read_bytes(), FIXTURE),
        ((ROOT / "burn/Cargo.lock").read_bytes(), LOCK),
    ):
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("changed observer, fixtures or Burn lock")
    return code


def prepare(work):
    code = check_sources()
    files = [ROOT / "Cargo.lock", ROOT / "burn/Cargo.lock"]
    for folder, extra in CRATES.items():
        base = ROOT / folder
        files.append(base / "Cargo.toml")
        for name in ("src", *extra):
            files.extend(
                p for p in (base / name).rglob("*") if p.suffix in (".rs", ".cu", ".h")
            )
    work.mkdir()
    for path in files:
        target = work / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    parent = work / "burn/src/supervised/tests/window"
    (parent / "timing").mkdir(parents=True)
    with parent.with_suffix(".rs").open("a") as test:
        test.write("\nmod timing;\n")
    (parent / "timing.rs").write_bytes(code)
    shutil.copyfile(
        work / "burn/bench/supervised/fixture.rs", parent / "timing/fixture.rs"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="new disposable directory")
    prepare(cli.parse_args().directory.resolve())
