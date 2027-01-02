# usage: python3 -BS runner.py --cpu N [--records DIR] [--check]
"""Bind the guarded build and run the unchanged inventory timing procedure."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

if Path(__file__).with_name("engine.py").exists():
    import engine
else:
    sys.path[1:1] = [
        str(Path(__file__).resolve().parents[1] / "window"),
        str(Path(__file__).resolve().parents[1]),
    ]
    from window import runner as engine
from panel import (
    PANELS,
    attempt,
    check_load,
    check_metadata,
    digest,
    encoded,
    read,
    require,
    seeds,
)

HERE = Path(__file__).resolve().parent
USAGE = "python3 -BS runner.py --cpu N [--records DIR] [--check]"
FILES = {
    "engine.py": "window/runner.py",
    "model_base.py": "window/model.py",
    "panel.py": "window/panel.py",
    "runner.py": "guarded/runner.py",
    "model.py": "guarded/model.py",
    "seeds.sha256": "guarded/seeds.sha256",
    "base.sha256": "window/base.sha256",
    "replay.py": "replay.py",
    "collect.py": "collect.py",
}


def identities():
    cfg = json.loads((HERE / "build.json").read_bytes())
    study = HERE / "study.sha256"
    require(
        cfg["binary"] == digest(HERE / "system-runner")
        and cfg["study"] == digest(study),
        "changed executable or study",
    )
    inventory = {line[66:]: line[:64] for line in study.read_text().splitlines()}
    for name, path in FILES.items():
        require(digest(HERE / name) == inventory[engine.PREFIX + path], "changed input")
    for key, name in (
        ("runner", "runner.py"),
        ("validator", "panel.py"),
        ("model", "model.py"),
        ("sampler", "replay.py"),
        ("collector", "collect.py"),
    ):
        require(cfg[key] == digest(HERE / name), "program identity")
    for key, name in (("seeds", "seeds.sha256"), ("source", "base.sha256")):
        require(cfg[key] == (HERE / name).read_text().split()[0], "changed commitment")
    return cfg


def collect(args):
    cfg = identities()
    host = engine.pin(args.cpu)
    check_metadata(host, cfg)
    values = seeds(HERE / "seeds.txt", cfg["seeds"])
    env = {
        "PATH": os.defpath,
        "LANG": "C",
        "RAYON_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    proof = HERE / "checked.json"
    receipt = encoded(
        {
            "binary": cfg["binary"],
            "study": cfg["study"],
            "host": host,
            "passed": 6,
            "failed": 0,
            "ignored": 1,
        }
    )
    if args.check:
        observation = engine.load()
        print(host, observation, flush=True)
        check_load(observation, host)
        result = subprocess.check_output(
            [HERE / "system-runner", "compute::window::", "--test-threads=1"], env=env
        )
        require(b"6 passed; 0 failed; 1 ignored" in result, "incomplete offline checks")
        engine.write_new(proof, receipt)
        print("runner checks passed")
        return
    require(
        proof.is_file() and proof.read_bytes() == receipt,
        "missing or changed offline checks",
    )
    folder = args.records
    folder.mkdir(parents=True, exist_ok=True)
    require(
        not folder.is_symlink() and not any(folder.iterdir()),
        "choose an empty directory",
    )
    marker = HERE / f"started-{cfg['study']}.json"
    engine.write_new(marker, encoded(attempt("develop", host, cfg, None, None)))
    for key in PANELS:
        require(identities() == cfg, "changed build")
        engine.run(folder, env, host, cfg, values, key)
    require(
        marker.read_bytes()
        == (folder / f"{host['arch']}-develop.attempt.json").read_bytes(),
        "changed start",
    )
    read(folder, PANELS, host, cfg, values)
    engine.write_new(folder / f"{host['arch']}-checked.json", receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--records", type=Path, default=Path("records"))
    cli.add_argument("--check", action="store_true")
    collect(cli.parse_args())
