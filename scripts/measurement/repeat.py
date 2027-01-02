"""Run inspected single-host collectors on their original, verified source trees."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .catalog import regular, require
from .checkout import export_sources
from .storage import inspect

# Some catalog entries quote commands on several hosts or fragments of a protocol.
# Pin the reviewed scripts exactly. Never execute an arbitrary catalog field.
RECIPES = {
    "affinity": "3dd2f525ae49f0c61b8ad68180adffcce2c0e80d32c456706c25c6fdac0d53e8",
    "agreement": "a4721853c9a6037ffa5cecbe746b561e661c2874ed41e3b36d47dde041f75e93",
    "amortized": "50a0e4f5a400cf4969f72f9df264606f82c16a7710f4f55b746ab8b456331386",
    "backups": "2512c79f915fe2ffd4557db19b80364bbb6bd98977d124b45a2beaee39bc52cd",
    "barriers": "804d5df092e3454b1de774a61cdefc1c35cb6a0a64dd7a8231e0b24e729b0e62",
    "blocks": "4e80adc24fcf6b60625abd06320f3e55fd0765bcc7b92b8d3d56c0fa16da0639",
    "compact": "bc706a4646a1602525afff1315578e29137f555ee65fa6d0d7cd0ce1f639c338",
    "defaults": "d22fca4f8452875df04848ff9fdec60bca1ea6ce7fe1546cccacee787d7dec4d",
    "execution": "45bbfbd0cfdf878ddfd4d91f8eb541cea3be5768bfb04561e0a78653ad42e4a7",
    "hostgraph": "580289b54f1f0c23dba8b0793b333f5a7d5147b3250ba57342fbe3fbb4d716d9",
    "incumbent": "0a4b8669961a6970a678ed7623d8531e8fd6c9d819b0c980a8ba431fd4b933a1",
    "menus": "72afcf1d1c65797eb2108c99e4e190237b489d72caf1352c3daa8c59ea60681d",
    "propagation": "87626606f289b4e668411a48b823cf024d65722c5b4c7c99c167613a24d9e763",
    "recommend": "d9a3b89d1a454f183aaecf5ae713f68ae49481bd6b106a4686d54317c1fb6ae8",
    "rivals": "301a831adc40538046a3d889778fd6209bdab08a36da20a5ddedb4dbfa461db7",
    "scoped": "e9f4aa54b231735cab25b2f36b118fac86585d0942256abb79fe20a2ef1f7d02",
    "sessions": "ab483ae13733c211ba21515051ecfb04a056025b5436c894eb2d8ed695531c08",
    "siblings": "05effd377f3d027d8b346befe4985a2161009e8d28121bfa44928e15ac167a55",
    "sweeps": "edc9b80d47745ffaa2c4119cc5448d758e1a26bfc25a2aa111720bd9fa81ac76",
    "tailbatch": "cea68461e713c5c04e20a899340ccec4e4e964f1475a49b1a9d8c6518a82e895",
    "tracking": "d3975a68cd9024863a8ba9fa26ea8877a86753bbf2c12a52843916083ec26386",
    "units": "911f6ebf22aece270de522de76db197ba21fd38265373492374ec7a843cc0a2f",
    "warp": "eda6b7fbf97b7ff8172f1605d85f168ba70ba1fc571428bf534818263371272e",
}

OPENING = Path("bench/compare/compute/width/opening")


def recipe(group):
    name = group["id"].removeprefix("compute-")
    text = "\n".join(group["reproduce"]) + "\n"
    require(
        group["id"] == "compute-" + name
        and hashlib.sha256(text.encode()).hexdigest() == RECIPES.get(name),
        f"unrecognized collection commands for {name}",
    )
    return text


def prepare(root, catalog, name):
    lab = root / "archives/lab"
    lab.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=name + ".", dir=lab))
    print("Retaining the sources and fresh results in", work, flush=True)
    source = work / "source"
    export_sources(root, list(catalog.values()), source, study="compute-" + name)
    return source


def core(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    return tuple(
        int((path / field).read_text()) for field in ("physical_package_id", "core_id")
    )


def endplay_inputs(catalog, folder, env, name):
    # Preserve the recorded weights and released seeds separately from fresh timings. Validate the full group before using any input.
    root = folder / "bench/compare/compute/parallel"
    inspect(catalog["compute-endplay"], folder)
    env["INPUT"] = str(root / "endplay/records/input")
    if name == "tailbatch":
        inspect(catalog["compute-tailbatch"], folder)
        env["SEED_FILE"] = str(regular(root / "tailbatch/records/seed.hex"))


def affinity_inputs(source, group):
    # The command uses the old relative input path. Expose only the three verified inputs in the disposable tree, never the old replies.
    prefix = Path("bench/compare/compute/parallel/affinity/records/input")
    folder = source.parent / "inputs"
    inspect(group, folder)
    target = source / prefix
    target.mkdir(parents=True)
    for name in ("development.txt", "labels.tsv", "final.f32"):
        shutil.copyfile(regular(folder / prefix / name), target / name)


def environment(source, name, cpus):
    require(cpus, "no available CPU")
    cpu = str(min(cpus))
    env = dict(
        os.environ,
        CARGO_NET_OFFLINE="true",
        CARGO_INCREMENTAL="0",
        CARGO_TARGET_DIR=str(source.parent / "target"),
        GIT_CEILING_DIRECTORIES=str(source.parent),
        CPU=cpu,
        cpu=cpu,
    )
    env.setdefault("CARGO_BUILD_JOBS", "2")
    if name == "barriers":
        # With one thread `libtest` prefixes the first profile with the test name. The frozen parser expects all 60 lines to start with "root ".
        env["RUST_TEST_THREADS"] = "2"
    if name in ("hostgraph", "sessions", "tailbatch"):
        first = core(int(cpu))
        sensor = next((i for i in sorted(cpus) if core(i) != first), None)
        require(sensor is not None, "the CUDA sampler needs a second physical core")
        require(
            env.get("LD_LIBRARY_PATH"), "include cuBLAS and cuDNN in LD_LIBRARY_PATH"
        )
        env.update(SENSOR=str(sensor), SAMPLER=str(sensor))
        if name != "hostgraph" and env.get("RELEASE_LOG"):
            env["RELEASE_LOG"] = str(regular(Path(env["RELEASE_LOG"]).absolute()))
    if name == "propagation":
        require({3, 4, 5} <= cpus, "the propagation collector pins CPUs 3-5")
    if name == "blocks":
        require(5 in cpus, "the blocks collector pins CPU 5")
    if name == "affinity":
        require(
            len({core(i) for i in cpus}) >= 3,
            "the affinity collector needs three separate physical cores",
        )
    return env


def opening(source, part, records, env):
    records = records.absolute()

    def python(name, *args):
        subprocess.run(
            ["python3", "-BS", OPENING / name, *args], cwd=source, env=env, check=True
        )

    if part == "review":
        # The switch arm runs separately but the historical reader expects its table beside the x86 game table. Never edit the input folders.
        joined = source.parent / "joined"
        for host, game in (("x86", "games"), ("arm", "matches")):
            (joined / host).mkdir(parents=True)
            for name in ("audit", "sham", "clock", game):
                file = regular(records / host / f"{name}.tsv")
                shutil.copyfile(file, joined / host / file.name)
        shutil.copyfile(
            regular(records / "switch/switch.tsv"), joined / "x86/switch.tsv"
        )
        python("review.py", "--records", joined, "--fresh", records / "results")
        return
    records.mkdir(parents=True, exist_ok=True)
    output = records / part
    require(
        not output.exists() and not output.is_symlink(),
        f"choose a new directory for {output}",
    )
    python("test_opening.py")
    subprocess.run(
        ["bash", OPENING / "repeat.sh", part, env["cpu"], output],
        cwd=source,
        env=env,
        check=True,
    )


def repeat(root, catalog, args):
    name = args.study
    if name == "opening":
        require(
            args.part and args.records and not args.show,
            "opening needs --part x86|arm|switch|review and --records DIRECTORY",
        )
    else:
        require(
            args.part is None and args.records is None,
            "--part and --records apply only to opening",
        )
        text = recipe(catalog["compute-" + name])
        if args.show:
            print(text, end="")
            return
    source = prepare(root, catalog, name)
    env = environment(source, name, os.sched_getaffinity(0))
    if name in ("hostgraph", "sessions", "tailbatch"):
        endplay_inputs(catalog, source.parent / "inputs", env, name)
    if name == "affinity":
        affinity_inputs(source, catalog["compute-affinity"])
    if name == "opening":
        opening(source, args.part, args.records, env)
    else:
        script = source.parent / "collect.sh"
        script.write_text(text)
        subprocess.run(
            ["bash", "-euo", "pipefail", script], cwd=source, env=env, check=True
        )
