"""Post hoc P95 sensitivity to two fixed optimizer cleanup positions."""

import argparse
import gzip
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import review

# One-based indices including warmups. Four parameter tensors times four
# exported groups reach the 256-root limit once every 16 intervals.
FIRST = 4
MARKED = (16, 32)


def summarize(samples):
    hits = 0
    kept = []
    for block in samples:
        review.require(len(block) == 31, "unexpected warmup count")
        cutoff = review.p95(block)
        hits += sum(block[i - FIRST] >= cutoff for i in MARKED)
        kept.append([v for i, v in enumerate(block, FIRST) if i not in MARKED])
    return hits, kept


def rows(cases, modes):
    for case, trials in cases.items():
        review.require(not any(t["issues"] for t in trials), "unmatched trajectory")
        blocks = review.blocks(trials, "times_ns", modes)
        hits, kept = zip(*(summarize(side) for side in blocks), strict=True)
        full = review.compare_blocks(*blocks)["p95"]
        reduced = review.compare_blocks(*kept)["p95"]
        yield [
            case,
            " / ".join(map(str, hits)),
            f"{full['median_ratio']:.4f}",
            f"{reduced['median_ratio']:.4f}",
            sum(x < 1 for x in reduced["ratios"]),
        ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--window", action="store_true")
    cli.add_argument("--readme", action="store_true")
    args = cli.parse_args()
    from run import PUBLICATION, WINDOW

    design = WINDOW if args.window else PUBLICATION
    root = design.directory
    data = gzip.decompress((root / review.ARCHIVE).read_bytes())
    cases = review.restore(data, (root / "versions.txt").read_bytes(), design)
    output = "\n".join(
        review.table(
            "Case,Marked at or Above P95,Full Ratio,Reduced Ratio,Reduced Wins",
            rows(cases, design.modes),
        )
    )
    if args.readme:
        text = (root / "README.md").read_text()
        review.require(review.sha(data) in text and output in text, "stale sensitivity")
    print(output)


if __name__ == "__main__":
    main()
