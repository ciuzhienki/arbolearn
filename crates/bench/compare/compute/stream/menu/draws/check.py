# usage: python3 -BS draws/check.py --records DIRECTORY
"""Cross-check ordered bootstrap implementations using development and synthetic inputs."""

import argparse
import json
import lzma
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import ORDER, intervals
from draws import ordered
from records import digest, require


def checks(records):
    file = records / "development.jsonl.xz"
    info = json.loads((records / "development.json").read_bytes())
    require(
        info["seeds"] == 96 and info["sha256"] == digest(file), "changed development"
    )
    actual = [[] for _ in range(4)]
    with lzma.open(file) as src:
        for line in src:
            for j, pair in enumerate(json.loads(line)):
                all_rows, prefix = pair["arms"]
                for k, (left, right) in enumerate(
                    zip(prefix["windows"], all_rows["windows"], strict=True)
                ):
                    actual[2 * j + k].append(
                        (left["huber_sum"] - right["huber_sum"]) / left["end"]
                    )
    require(all(len(v) == 96 for v in actual), "incomplete inputs")
    synthetic = [
        [0.0] * 96,
        [1.0] * 96,
        [-1.0] * 96,
        [1e16, 1.0, -1e16, 0.0] * 24,
        [-0.05, 0.0, 0.05] * 32,
        [0.0] * 95 + [1.0],
        [0.0] * 95 + [-1.0],
    ]
    vectors = list(map(tuple, actual + synthetic))
    args = (vectors, intervals.SEED, intervals.BOOTSTRAP, ORDER)
    expected = ordered.python(*args)
    observed = ordered.rust(*args)
    require(expected == observed, "bootstrap discrepancy")
    print(
        "Exact agreement on", len(vectors), "vectors and", intervals.BOOTSTRAP, "draws"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    checks(parser.parse_args().records)
