"""Run the six short native controls again with a minimal second job per menu."""

import argparse
import gzip
import hashlib
import subprocess
from pathlib import Path

import collect as c
from collect import require


def main(out, worker):
    panels = ("a", "b")
    caps = {}
    for line in (out / "selection.tsv").read_text().splitlines()[1:]:
        panel, task, b, k, _, _, _, keep = line.split()
        if panel == "validation" and keep == "1":
            caps[task, int(b)] = [int(k)]
    digest = hashlib.sha256()
    native = ("T16", "Drawn", "Adaptive", "Matched", "Resume", "Tuned")
    count = 0
    for panel in panels:
        data = gzip.decompress((out / f"{panel}.txt.gz").read_bytes())
        jobs = []
        for job in c.jobs(panel, caps):
            fields = job.split()
            fields[-2:] = [",".join(native), "B3"]
            jobs.append(" ".join(fields) + "\n")
        rerun = subprocess.check_output(
            [worker.resolve()], input="".join(jobs).encode()
        )
        for old, new in zip(c.rows(data), c.rows(rerun), strict=True):
            require(old[:4] == new[:4] and old[5] == new[5], "menu changed")
            require(
                set(new[-1]) == {(64, m) for m in native} | {(512, "B3")},
                "incomplete replay",
            )
            for key, (action, initial, _, trace) in new[-1].items():
                a, r, _, samples = old[-1][key]
                require((action, initial, trace) == (a, r, samples), "decision changed")
                require(len(trace.split()) == key[0], "pull count")
                if key[0] == 64:
                    require(initial == 1, "root setup")
                    count += 1
                    digest.update(
                        f"{panel} {old[0]} {old[1]} {key[1]} {a} {r} ".encode()
                        + trace
                        + b"\n"
                    )
    require(count == 6144, "native replay count")
    print(count, digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    options = parser.parse_args()
    main(options.records, options.worker)
