"""Review restored records or repeat the frozen schedule with current clocks."""
# usage: python3 -BS review.py --records DIR [--worker PATH --fresh TABLES]

import argparse
import gzip
import json
import subprocess
from pathlib import Path

import comparisons
import diagnose
import observe
from panel import (
    HERE,
    ROOT,
    STAGES,
    TASKS,
    decode,
    plans,
    require,
    script,
    sha,
    signature,
    table,
)


def sources():
    lock = json.loads((HERE / "freeze.json").read_bytes())
    inventory = (HERE / "source.sha256").read_bytes()
    require(sha(inventory) == lock["sources"], "source inventory")
    for line in inventory.decode("ascii").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        require(
            path.is_relative_to(ROOT)
            and path.is_file()
            and path.resolve() == path
            and sha(path.read_bytes()) == expected,
            "wrong input " + name,
        )
    return lock


def inventory(folder, schedule):
    expected = {name + ".tsv.gz" for name in schedule}
    require(folder.is_dir() and not folder.is_symlink(), "missing archive")
    files = list(folder.iterdir())
    require(
        {p.name for p in files} == expected
        and all(p.is_file() and not p.is_symlink() for p in files),
        "incomplete archive",
    )
    return signature({p.name: sha(p.read_bytes()) for p in files})


def collect(path, worker, batch):
    result = subprocess.run(
        [worker.resolve()], input=script(batch), stdout=subprocess.PIPE, check=True
    )
    with path.open("xb") as dest:
        dest.write(gzip.compress(result.stdout, compresslevel=4, mtime=0))


def analyze(frames, selected):
    out = diagnose.tables()
    tuned, content = comparisons.choose(frames["dev"])
    require(selected == content, "changed development choice")
    require(list(frames) in (["dev", "validation"], list(STAGES)), "stage coverage")
    effects = {}

    def add(stage, groups):
        n = STAGES["a"] + STAGES["b"] if stage == "blind" else STAGES[stage]
        require(
            set(groups) == set(TASKS) and all(len(x) == n for x in groups.values()),
            "incomplete stage",
        )
        effects[stage] = {}
        for task, group in groups.items():
            diagnose.aggregate(out, stage, task, group)
            diagnose.mechanisms(out, stage, task, group)
            effects[stage][task] = comparisons.assess(out, stage, task, group, tuned)

    for stage, groups in frames.items():
        add(stage, groups)
    qualified = comparisons.qualify(out, effects)
    if "a" in frames:
        require(any(qualified.values()), "ineligible blind stage")
        add("blind", {t: frames["a"][t] + frames["b"][t] for t in TASKS})
        comparisons.confirm(out, effects, qualified)
    for rows in out.values():
        require(all(len(row) == len(rows[0]) for row in rows), "table shape")
    return any(qualified.values()), {
        name + ".tsv": table(rows) for name, rows in out.items() if len(rows) > 1
    }


def review(folder, worker=None, fresh=None):
    sources()
    require(bool(worker) == bool(fresh), "supply worker and fresh together")
    schedule = dict(plans(HERE / "reveals.json"))
    if worker:
        folder.mkdir()
    else:
        require(
            inventory(folder, schedule) == (HERE / "records.sha256").read_bytes(),
            "archive bytes",
        )
    locked = (HERE / "selected.tsv").read_bytes()
    occupied, hashes, frames = set(), {}, {}
    try:
        for stage, batch in schedule.items():
            if worker:
                collect(folder / (stage + ".tsv.gz"), worker, batch)
            frames[stage] = observe.groups(batch, folder, stage, occupied, hashes)
            if stage == "dev":
                require(
                    comparisons.choose(frames[stage])[1] == locked, "selection lock"
                )
            if stage == "validation" and "a" in schedule:
                require(analyze(frames, locked)[0], "failed screening gate")
        require(
            signature(hashes) == (HERE / "decisions.sha256").read_bytes(),
            "non-clock disagreement",
        )
        passed, tables = analyze(frames, locked)
        require(passed == ("a" in schedule), "screening rule")
        if worker:
            fresh.mkdir()
            for name, data in tables.items():
                (fresh / name).write_bytes(data)
        else:
            for name, data in tables.items():
                require(data == (HERE / name).read_bytes(), "table mismatch " + name)
    finally:
        decode.panels.close()
        decode.boxes.close()
        decode.schedule.close()
    print(
        f"Verified {len(schedule)} stages, {len(occupied)} distinct starts, all first-child tapes, labels, and selections."
    )
    if worker:
        print("All deterministic fields match. Fresh timing summaries are separate.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--worker", type=Path)
    cli.add_argument("--fresh", type=Path)
    a = cli.parse_args()
    review(a.records, a.worker, a.fresh)
