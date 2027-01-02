"""Compare aligned timing blocks with explicit experiment-wide error control."""

import json
import math
import statistics

from _timing import p95

from _regression.identity import check_workloads


def interval(values, *, comparisons=1):
    """Two-sided sign interval for one median within a 95% family.

    Divide the error budget between both tails and all comparisons.
    Only the pairs within a series must be independent. Return no finite
    interval when even the observed extremes have insufficient coverage.
    """
    if type(comparisons) is not int or comparisons < 1:
        raise ValueError("positive comparison count required")
    n = len(values)
    ordered = sorted(values)
    tails = 0
    lower = None
    for k in range(n // 2):
        tails += math.comb(n, k)
        if 40 * comparisons * tails > (1 << n):
            break
        lower = k
    if lower is None:
        return None
    return ordered[lower], ordered[-1 - lower]


def sign_probability(worse, n):
    """Exact one-sided tail. Ties in the denominator count against a regression."""
    if not 0 <= worse <= n or n < 1:
        raise ValueError("invalid sign counts")
    return sum(math.comb(n, i) for i in range(worse, n + 1)) / (1 << n)


def valid_block(block, repeat):
    """A worker and a historical baseline must supply the same raw nanoseconds."""
    return (
        isinstance(block, list)
        and repeat > 0
        and len(block) == repeat
        and all(type(x) is int and x > 0 for x in block)
    )


def _valid_times(values):
    return all(not isinstance(x, bool) and 0 < x < math.inf for x in values)


def compare_blocks(native, reference):
    if not native or len(native) != len(reference):
        raise ValueError("missing paired timing blocks")
    results = {}
    for key, metric in (("median", statistics.median), ("p95", p95)):
        ratios = []
        for rust, jax in zip(native, reference, strict=True):
            if (
                not rust
                or len(rust) != len(jax)
                or not _valid_times(rust)
                or not _valid_times(jax)
            ):
                raise ValueError("malformed paired timing block")
            ratios.append(metric(rust) / metric(jax))
        if not _valid_times(ratios):
            raise ValueError("invalid timing ratio")
        bounds = interval(ratios)
        # One-sided sign test. Ties stay in the denominator so they
        # never count as evidence against a nonpositive median change.
        wins = sum(r > 1 for r in ratios)
        n = len(ratios)
        results[key] = {
            "ratios": ratios,
            "median_ratio": statistics.median(ratios),
            "p": sign_probability(wins, n),
            "interval": bounds,
            "slower": None if bounds is None else bounds[0] > 1,
        }
    return results


def summarize(samples, units):
    times = [x for block in samples for x in block]
    if not times or any(not block for block in samples) or not _valid_times(times):
        raise ValueError("invalid timings")
    median = statistics.median(times)
    cutoff = p95(times)
    # Paired tests use each block's own quantile. Also report which
    # blocks contributed to the pooled tail, without breaking ties at
    # the cutoff or excluding any calls from the comparison.
    return {
        "median_us": median / 1e3,
        "p95_us": cutoff / 1e3,
        "pooled_p95": {
            "cutoff_ns": cutoff,
            "equal_by_block": [block.count(cutoff) for block in samples],
            "above_by_block": [sum(x > cutoff for x in block) for block in samples],
        },
        "per_second": units * 1e9 / median,
        "blocks_ns": samples,
    }


def apply_holm(cases):
    """Correct across all requested cases, metrics and comparators."""
    tests = [
        (f"{name}/{group}/{metric}", row)
        for name, case in cases.items()
        for group in ("paired", "previous")
        for metric, row in case.get(group, {}).items()
    ]
    if any(isinstance(row["p"], bool) or not 0 <= row["p"] <= 1 for _, row in tests):
        raise ValueError("invalid probability for Holm correction")
    tests.sort(key=lambda pair: pair[1]["p"])
    adjusted = 0.0
    failures = []
    for i, (name, row) in enumerate(tests):
        adjusted = min(1.0, max(adjusted, (len(tests) - i) * row["p"]))
        if "ratios" in row:
            # Holm tests for a slowdown. Failure to reject alone says
            # nothing about the size of a slowdown still compatible with
            # these pairs. The interval is a separate Bonferroni bound.
            row["family_size"] = len(tests)
            row["family_interval"] = interval(row["ratios"], comparisons=len(tests))
        row["holm_p"] = adjusted
        row["regression"] = adjusted <= 0.05
        if row["regression"]:
            failures.append(name)
    return failures


def _same_metadata(left, right):
    # JSON distinguishes true, 1 and 1.0, even inside case and affinity data.
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _check_errors(name, case, record):
    """Match regression.check_outputs without importing either compute backend."""
    if case.is_affine:
        fields = {"action", "visits", "value", "improved", "policy_value", "qvalues"}
    elif case.units[0] == "steps":
        fields = {"returns"}
    elif case.operation == "policy":
        fields = {"policy", "value"}
    else:
        fields = {"value"}
    for key in ("max_abs_error", "control_error"):
        # Timing-only archives have no error table. A recorded table must
        # account for every output of that case, even when the error is zero.
        if key not in record:
            continue
        errors = record[key]
        if not isinstance(errors, dict) or errors.keys() != fields:
            raise ValueError(f"invalid baseline {key} fields for {name}")
        for field, error in errors.items():
            limit = 0 if field in {"action", "visits"} else 2e-12
            if type(error) not in (int, float) or not 0 <= error <= limit:
                raise ValueError(f"invalid baseline {key}.{field} for {name}")


def baseline_data(path, current, cases):
    """Accept only a run with the same input, timing and resource contract."""
    source = json.loads(path.read_text())
    if not isinstance(source, dict) or not all(
        isinstance(source.get(key), dict) for key in ("options", "results")
    ):
        raise ValueError("invalid baseline metadata")
    for key in (
        "version",
        "platform",
        "python",
        "cpu_affinity",
        "threads",
        "preallocate",
        "accelerator",
    ):
        if key not in source or not _same_metadata(source[key], current[key]):
            raise ValueError(f"incompatible baseline {key}")
    options = source["options"]
    for key in ("blocks", "repeat", "warmup", "workers", "cuda", "native_only", "seed"):
        if key not in options or not _same_metadata(
            options[key], current["options"][key]
        ):
            raise ValueError(f"incompatible baseline {key}")
    result = {}
    for name, case in cases.items():
        record = source["results"].get(name)
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("rust"), dict)
            or not _same_metadata(record.get("case"), case.metadata())
        ):
            raise ValueError(f"incompatible or missing baseline case {name}")
        if case.is_affine:
            check_workloads(
                f"baseline {name}",
                *(record[k] for k in ("rust", "jax", "control") if k in record),
            )
        _check_errors(name, case, record)
        rust = record["rust"]
        blocks = rust.get("blocks_ns")
        peak = rust.get("peak_mib")
        if (
            not isinstance(blocks, list)
            or len(blocks) != options["blocks"]
            or not all(valid_block(b, options["repeat"]) for b in blocks)
            or not isinstance(rust.get("numpy"), str)
            or not rust["numpy"].strip()
            or type(peak) not in (int, float)
            or not 0 < peak < math.inf
        ):
            raise ValueError(f"invalid baseline timings for {name}")
        result[name] = rust
    return result
