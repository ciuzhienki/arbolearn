"""Generate a private transport worker from the frozen resident experiment."""

import argparse
import hashlib
import json
from pathlib import Path
from textwrap import indent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
RESIDENT = Path("crates/bench/compare/compute/parallel/resident")
BOARD = Path("crates/bench/compare/src/othello")
KERNEL = Path("crates/burn/examples/othello/training/resident/kernel.rs")
BRIDGE = RESIDENT.parent / "transport/bridge.rs"

# Include all board sources. The local inventory also binds bridge.rs and this file.
FROZEN = {
    RESIDENT
    / "worker.rs": "866faf6fb65b2b0f0699343b778bbf722f68e0974b43ab39a8423d97ce58af59",
    RESIDENT
    / "trace.rs": "00a7cfda67a257ca2645d3cde97c3f21be0a24b7a5e5a31ba5438888bbea8e53",
    RESIDENT
    / "tests.rs": "069d2c4af6e9d5cb878df2547ce45836808292cdc2a3583b52a8f2792a38c347",
    KERNEL: "96ed6145d852bdea02e58abbf1ff6be7da7ee787e843d07cb5eec707335edcc8",
    BOARD
    / "bitboard.rs": "b28d8c9f4cc80d577df05ec3ca6aa2b396f5580c43a42acf6f9457f3b0cb7bb0",
    BOARD
    / "board.rs": "8898a21cb32b0865fa1277f8f5e896abb624e28f151d811e3121bad3aed44b00",
    BOARD
    / "checks.rs": "63aa75aa05c48ba92eb70fbc34d277171c616496a249cd698355a2ebc1ab36f0",
    BOARD
    / "evaluation.rs": "c09d44578f90d9c75efdcaa5ebdd19a1f6c079f6b8c1910a528395d9bdec7c05",
    BOARD
    / "policy.rs": "22750c7229d53307c4f0050af549e3783db3c5e7df520bec8f0ff55f8beff435",
    BOARD
    / "select.rs": "d1e4db8143f0159614e2cd2540f082fe0af9a219bfbdae5687ca9f104473f9a7",
    BOARD
    / "solver.rs": "dff10576f08375d257f4ea277842df7a5ea18b3abe252551a7482b308bbe04c2",
    BOARD
    / "solver_tests.rs": "e04d20f894c2808e0da33caedb8e85b07187af9ee8af8aee2e6f64ccabf7d8cb",
    BOARD
    / "state.rs": "18d8b80ee74903099c4aa1f5212d898c1428dff45a0db73b4c25f8027c4167a7",
}


def inputs():
    """List every Rust input, including modules Rust opens during compilation."""
    return tuple(ROOT / path for path in (*FROZEN, BRIDGE))


def _read():
    sources = {}
    for path in inputs():
        rel = path.relative_to(ROOT)
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"missing or redirected module {rel}")
        data = path.read_bytes()
        if rel in FROZEN and hashlib.sha256(data).hexdigest() != FROZEN[rel]:
            raise ValueError(f"changed frozen source {rel}")
        sources[rel] = data.decode("utf-8")
    return sources


def _edit(text, old, new):
    count = text.count(old)
    if not old or count != 1:
        raise ValueError(f"expected one match, found {count} for {old!r}")
    return text.replace(old, new, 1)


def _path(rel):
    absolute = str(ROOT / rel)
    if any(ord(c) < 32 for c in absolute):
        raise ValueError("control character in Rust module path")
    return f"#[path = {json.dumps(absolute, ensure_ascii=False)}]"


MODES = '"host" | "bridge" | "replay" | "eager" | "capture" | "queue"'


def _tests(src):
    # Preserve the parent tests outside the panel boundaries and list of modes.
    src = _edit(
        src,
        '["host", "eager", "capture", "queue"]',
        '["host", "bridge", "replay", "eager", "capture", "queue"]',
    )
    src = _edit(
        src,
        '["32 128 32 true", "128 255 1 false", "32 224 32 false"]',
        '["32 0 32 true", "128 127 1 false", "32 96 32 false"]',
    )
    for old, new in (
        ("32 127 1 true", "32 128 1 true"),
        ("128 225 32 true", "128 97 32 true"),
        ("128 256 1 true", "128 129 1 true"),
        ("128 128 0 true", "128 0 0 true"),
        ("128 128 257 true", "128 0 129 true"),
        ("16 128 32 true", "16 0 32 true"),
        ("bad 32 128 32 true", "bad 32 0 32 true"),
        ("32 128 32 1", "32 0 32 1"),
        ("32 128 32 false extra", "32 0 32 false extra"),
    ):
        src = _edit(src, old, new)
    for suffix in ["let mut trace", "let b"]:
        src = _edit(
            src,
            'request("r host 32 128 1 true")?;\n    ' + suffix,
            'request("r host 32 0 1 true")?;\n    ' + suffix,
        )
    return "mod tests {\n" + indent(src, "    ") + "}"


def render() -> str:
    """Return one worker.rs body without writing any files."""
    source = _read()
    worker = source[RESIDENT / "worker.rs"]
    for old, new in (
        ("//! Four schedules", "//! Six schedules"),
        ('#[path = "../../../src/othello/bitboard.rs"]', _path(BOARD / "bitboard.rs")),
        ('#[path = "../../../src/othello/board.rs"]', _path(BOARD / "board.rs")),
        (
            '#[path = "../../../../../burn/examples/othello/training/resident/kernel.rs"]',
            _path(KERNEL),
        ),
        ("mod trace;", _path(RESIDENT / "trace.rs") + "\nmod trace;"),
        ("mod board;", "mod board;\n" + _path(BRIDGE) + "\nmod bridge;"),
        ("const DEV: usize = 256;", "const DEV: usize = 128;"),
        (
            'if !matches!(req.mode, "host" | "eager" | "capture" | "queue")\n        ||',
            f"if !matches!(\n        req.mode,\n        {MODES}\n    ) ||",
        ),
        ("!(DEV / 2..=DEV - req.n).contains(&req.start)", "req.start > DEV - req.n"),
        ("budget and dev-b slice", "budget and panel slice"),
        (
            "|| (b.own | b.opp).count_zeros() != 14",
            "|| b.passes != 0\n        || !matches!((b.own | b.opp).count_zeros(), 4 | 8 | 14)",
        ),
        ("a 14-empty development decision", "a 4-, 8- or 14-empty decision"),
        (
            "    graph: CudaResidualBatch<'a>,",
            """    graph: CudaResidualBatch<'a>,
    bridge: bridge::HostUpload,
    replay: bridge::HostUpload,""",
        ),
        ("let eager = net.prepare_resident(", "let mut eager = net.prepare_resident("),
        (
            "    Ok((Plan { n, eager, graph }, info))",
            """    let bridge = bridge::HostUpload::warm(&mut eager, n)?;
    let replay = bridge::HostUpload::warm(&mut graph, n)?;
    Ok((
        Plan {
            n,
            eager,
            graph,
            bridge,
            replay,
        },
        info,
    ))""",
        ),
        ("mut predict: impl FnMut(&[f32])", "mut predict: impl FnMut(Vec<f32>)"),
        ("predict(&vec![0.; n * INPUT])", "predict(vec![0.; n * INPUT])"),
        (
            "fn host(\n    net: &CudaResidual,",
            "fn host(\n    mut predict: impl FnMut(Vec<f32>) -> Result<Vec<f32>>,",
        ),
        (
            "let (children, x) = successors(n, requests)?;\n            let scores = net.predict(&x)?;",
            "let (children, x) = successors(n, requests)?;\n            let scores = predict(x)?;",
        ),
        (
            "work.finish_host(n, config.budget, |x| Ok(net.predict(x)?))?",
            "work.finish_host(n, config.budget, predict)?",
        ),
        ('if req.mode == "host" {', "if bridge::on_host(req.mode) {"),
        (
            "let columns = host(net, &model, &roots, config, &mut work, audit)?;",
            """let columns = host(
            |x| bridge::predict(req.mode, net, plan, x),
            &model,
            &roots,
            config,
            &mut work,
            audit,
        )?;""",
        ),
        ("let mut trace = Trace::new(req)?;", "let mut trace = bridge::trace(req)?;"),
        ("mod tests;", _tests(source[RESIDENT / "tests.rs"])),
    ):
        worker = _edit(worker, old, new)
    return worker


def write(work: Path) -> Path:
    """Create worker.rs exclusively in a separate working directory."""
    text = render()
    work = Path(work).resolve()
    if work in {path.parent for path in inputs()}:
        raise ValueError("output must be separate from module sources")
    work.mkdir(parents=True, exist_ok=True)
    path = work / "worker.rs"
    with path.open("xb") as out:
        out.write(text.encode("utf-8"))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    write(parser.parse_args().work)
