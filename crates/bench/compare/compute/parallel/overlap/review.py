"""Verify raw archives and recompute paired estimates and phase decisions."""

import io
import json
import sys
from pathlib import Path
from time import perf_counter_ns

from archive import digest, verify
from blocks import Blocks
from catalog import PHASES, ledger
from decision import active_bounds, qualify
from inputs import arguments, committed_words
from mirror import power
from summary import centers, geometry_table, slices


def source_id():
    root = Path(__file__).resolve().parent
    lock = (root / "source.sha256").read_bytes()
    sources = {
        "README.md",
        "protocol.md",
        "boxes.md",
        *(p.name for pattern in ("*.rs", "*.py") for p in root.glob(pattern)),
    }
    for line in lock.decode().splitlines():
        expected, name = line.split("  ", 1)
        if name not in sources or digest((root / name).read_bytes()) != expected:
            raise ValueError("missing, duplicate or changed source")
        sources.remove(name)
    if sources:
        raise ValueError("source omitted from lock")
    return digest(lock)


def review(phase, key, commitment, binary, receipt, folder):
    start = perf_counter_ns()
    n, domain = PHASES[phase]
    words = committed_words(phase, Path(key), commitment)
    scores, meta = verify(Path(folder), n, words, binary, receipt)
    data = Blocks().read(words, io.BytesIO(scores))
    if data.checked * 4 != len(scores) or len(data.block) != n:
        raise ArithmeticError("incomplete independent check")
    summary = {
        "phase": phase,
        "domain": domain.decode(),
        "blocks": n,
        "key_sha256": commitment,
        "receipt_sha256": receipt,
        "words_sha256": meta["words_sha256"],
        "ticks_sha256": meta["ticks_sha256"],
        "ticks_checked": data.checked,
        "ledger": ledger(),
        "collection": meta,
        "mirror": power(),
        "active_expected_bounds": active_bounds(),
        "analytic": geometry_table(),
        "slices": slices(data),
        "centers": centers(data),
        "comparisons": data.report(phase),
        "audit_ns": data.audit_ns,
    }
    summary["review_ns"] = perf_counter_ns() - start
    return summary


def combined(phase, args, prior):
    frozen = source_id()
    if phase == "dev":
        if prior is not None:
            raise ValueError("development takes one archive")
        result = review("dev", *args)
        result["budget_decisions"] = qualify(result)
    elif phase == "main":
        if prior is None or args[1] == prior[1] or args[3] == prior[3]:
            raise ValueError("main requires distinct prior commitments and archive")
        dev = review("dev", *prior)
        if not any(
            v["reason"] == "independent_measurement_required" for v in qualify(dev)
        ):
            raise ValueError("development ruled out starting main")
        result = review("main", *args)
        result["budget_decisions"] = qualify(dev, result)
        result["development_check"] = {
            k: dev[k]
            for k in (
                "phase",
                "domain",
                "blocks",
                "key_sha256",
                "receipt_sha256",
                "words_sha256",
                "ticks_sha256",
                "ticks_checked",
                "collection",
                "comparisons",
                "audit_ns",
                "review_ns",
            )
        }
    else:
        raise ValueError("unknown phase")
    if frozen != source_id():
        raise ValueError("source changed during review")
    result["source_lock_sha256"] = frozen
    return result


if __name__ == "__main__":
    parser = arguments()
    parser.description = __doc__
    parser.add_argument("binary_sha", help="pre-collection worker binary SHA-256")
    parser.add_argument("receipt_sha", help="post-collection run.json SHA-256")
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--development",
        nargs=5,
        metavar=(
            "DEV_KEY",
            "DEV_COMMITMENT",
            "DEV_BINARY_SHA",
            "DEV_RECEIPT_SHA",
            "DEV_FOLDER",
        ),
    )
    options = parser.parse_args()
    result = combined(
        options.phase,
        (
            options.key,
            options.commitment,
            options.binary_sha,
            options.receipt_sha,
            options.folder,
        ),
        options.development,
    )
    json.dump(result, sys.stdout, allow_nan=False, separators=(",", ":"))
    sys.stdout.write("\n")
