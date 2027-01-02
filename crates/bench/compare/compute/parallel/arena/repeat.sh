#!/usr/bin/env bash
# Rebuild the decisions in a new directory using the disclosed panel salts.
set -euo pipefail
test "$#" -eq 2
worker=$(realpath "$1")
dest=$(realpath -m "$2")
cd "$(dirname "$0")"
python3 -BS - "$worker" "$dest" <<'PY'
import json
import sys
from pathlib import Path

from gather import checked, gather
from panel import read
from review import HERE, frozen, same
from summary import export
from tasks import STAGES, require


worker, dest = map(Path, sys.argv[1:])
lock = frozen()
salts = json.loads((HERE / "reveals.json").read_bytes())
digests = json.loads((HERE / "decisions.json").read_bytes())
dest.mkdir()
seen, panels, runs = set(), {}, []
for stage, count in STAGES.items():
    salt = checked(stage, salts[stage])
    runs.append(gather(worker, dest, stage, salt, 0, count))
    raw = dest / f"{stage}-0-{count}.jsonl.gz"
    panels[stage] = read(dest, stage, salt, seen, chunks=[raw])
    require(panels[stage][2] == digests[stage], "fresh decisions or costs")
    print(stage, digests[stage], flush=True)
    same("choices.tsv", export(panels, runs)["choices.tsv"])
for name, data in export(panels, runs).items():
    if name not in ("runs.tsv", "cost.tsv", "particles.tsv"):
        same(name, data)
    with (dest / name).open("xb") as f:
        f.write(data)
require(frozen() == lock, "source changed")
PY
