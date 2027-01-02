"""One ephemeral L4 comparison. Send a checked binary and synthetic commands only."""

import gzip
import hashlib
from pathlib import Path

import modal

IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu24.04"
app = modal.App("arbolearn-propagation-check")
image = (
    modal.Image.from_registry(IMAGE, add_python="3.12")
    .entrypoint([])
    .env({"CUDA_PATH": "/usr/local/cuda"})
)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=8192,
    timeout=1200,
    max_containers=1,
    retries=0,
    block_network=True,
)
def compare(blob: bytes, stamp: str, commands: str, starts: str, rounds: int):
    import json
    import os
    import subprocess
    import tempfile
    import time
    from statistics import median

    binary = gzip.decompress(blob)
    if hashlib.sha256(binary).hexdigest() != stamp:
        raise ValueError("wrong executable")

    def query(columns):
        return [
            "nvidia-smi",
            "--query-gpu=" + columns,
            "-i",
            "0",
            "--format=csv,noheader,nounits",
        ]

    fields = "timestamp,pstate,utilization.gpu,clocks.sm,temperature.gpu,power.draw,memory.used"
    device = subprocess.check_output(query("name,driver_version"), text=True).strip()
    if "L4" not in device:
        raise ValueError(f"unexpected device {device}")
    meta = {
        "image": IMAGE,
        "gpu": device,
        "cpus": sorted(os.sched_getaffinity(0)),
        "fields": fields,
        "binary": stamp,
        "rounds": rounds,
        "interval_ms": 250,
        "cold_process_ns": [],
    }
    with tempfile.TemporaryDirectory() as folder:
        program = Path(folder) / "propagation"
        program.write_bytes(binary)
        program.chmod(0o700)

        def run(text, count, **env):
            start = time.monotonic_ns()
            call = subprocess.run(
                [program, str(count)],
                cwd=folder,
                check=False,
                input=text.encode("ascii"),
                env={**os.environ, **env},
                capture_output=True,
                timeout=850,
            )
            elapsed = time.monotonic_ns() - start
            if call.returncode:
                raise RuntimeError(call.stderr.decode("utf-8", "replace")[-2300:])
            return elapsed, call.stdout.decode("ascii")

        cold = []
        for line in starts.splitlines():
            with tempfile.TemporaryDirectory() as cache:
                duration, row = run(
                    line + "\n", 0, CUDA_CACHE_PATH=cache, XDG_CACHE_HOME=cache
                )
                meta["cold_process_ns"].append(duration)
                cold.append(row)

        samples = Path(folder) / "gpu.csv"
        with samples.open("xb") as out:
            monitor = subprocess.Popen([*query(fields), "-lms", "250"], stdout=out)
            try:
                meta["main_ns"], main = run(commands, rounds)
                if monitor.poll() is not None:
                    raise RuntimeError("monitor stopped before worker")
            finally:
                monitor.terminate()
                monitor.wait(timeout=10)
        files = {
            "cases.tsv": commands,
            "main.tsv": main,
            "cold.tsv": "".join(cold),
            "gpu.csv": samples.read_text(),
        }
        ratios = {}
        for row in main.splitlines():
            if row.startswith("pair\t"):
                _, ident, _, _, mode, _, old, new = row.split("\t")
                ratios.setdefault((ident, mode), []).append(int(new) / int(old))
        repeat = {k[0] for k, v in ratios.items() if median(v) > 1.25}
        if repeat:
            text = "".join(
                line
                for line in commands.splitlines(True)
                if line.split("\t")[0] in repeat
            )
            meta["diagnostic_ns"], files["diagnostic.tsv"] = run(text, 2 * rounds)
        files["run.json"] = json.dumps(meta, indent=2, sort_keys=True) + "\n"
        return gzip.compress(json.dumps(files).encode(), mtime=0)


@app.local_entrypoint()
def launch(binary: str, sha256: str, output: str):
    import json
    import sys

    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent)]
    from jobs import ROUNDS, cold, lines, requests, verify_inputs
    from portable import inspect

    program = inspect(Path(binary))
    if hashlib.sha256(program).hexdigest() != sha256:
        raise ValueError("wrong local executable")
    rows = requests(verify_inputs())
    dest = Path(output)
    dest.mkdir(parents=True)
    result = compare.remote(
        gzip.compress(program, compresslevel=1, mtime=0),
        sha256,
        lines(rows),
        lines(cold(rows)),
        ROUNDS,
    )
    files = json.loads(gzip.decompress(result))
    needed = {"main.tsv", "cases.tsv", "run.json", "cold.tsv", "gpu.csv"}
    if not needed <= files.keys() <= needed | {"diagnostic.tsv"}:
        raise ValueError("wrong remote output set")
    for name, text in files.items():
        with (dest / name).open("x") as out:
            out.write(text)
    print("Captured", len(rows), "paired cases on the L4")
