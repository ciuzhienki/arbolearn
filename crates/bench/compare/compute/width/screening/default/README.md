# Two Failed Attempts at Automatic One-Step Screening

Neither [initial adoption test](protocol.md) nor the [revision](revision/protocol.md) qualified. Keep [one-step screening](../README.md) available explicitly. The [subsequent study](../permanent/README.md) qualified a different proof for the default that avoids updating the bounds at every sweep.

Each machine compared 2,400 complete solves against the old solver, a duplicate of the new dense solver, the explicit option, and a fresh loop over public scores. Every decision, value bit, residual, sweep count, and measured work count agreed across the machines. The directed and 4,032 differential examples passed for each version and architecture. Work counts apply to the automatic arm. Each cell below gives the largest upper rank endpoint across all cases and both panels. A slow group costs at least 1.10 times its control. The first version has one order pair per input and the revision uses the median of nine paired ratios. A smaller count reflects both implementation and measurement changes.

| Version and CPU | Upper vs Previous | Upper vs Dense | Slow vs Previous | Slow vs Dense | Slow Duplicate | Worst vs Previous | Clock Seconds | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First HW1 | 1.049 | 1.017 | 4 | 0 | 0 | 1.131 | 154.75 | 29,720 |
| First HW4 | 1.145 | 1.124 | 217 | 126 | 205 | 1.970 | 278.17 | 29,056 |
| Revision HW1 | 1.017 | 1.013 | 1 | 0 | 0 | 1.640 | 926.09 | 29,800 |
| Revision HW4 | 1.096 | 1.032 | 65 | 3 | 12 | 1.197 | 1,615.08 | 29,092 |

The highest revised upper endpoints against the old binary on Stock, Cycle, Queue and Overhaul were respectively 0.113, 0.427, 0.183 and 0.199, rounded up. Both main panels passed the revision criteria on each host. Every duplicate interval contained one. Position and frequency effects still influence individual timings. For the first version, even the duplicate ratio reached 1.970 on HW4.

## Independent Failures

The [first independent challenge](blind/protocol.md) and its [revision](blind/revision/protocol.md) use 40 groups. The revised version adds a [boundary case](blind/revision/amendment.md). Ratios below compare each proposed default with previous production using separate executables linked into one worker. Entries are medians and ranks 10 and 31. Every result passed the independent numerical reconstruction.

| Trial and Case | HW1 | HW4 |
|---|---:|---:|
| First radio | 0.241 [0.239, 0.244] | 0.264 [0.251, 0.286] |
| First route | 0.526 [0.515, 0.539] | 0.770 [0.678, 0.808] |
| First margin | 0.798 [0.792, 0.806] | **2.115 [1.968, 2.242]** |
| Revision radio | 0.245 [0.241, 0.248] | 0.265 [0.257, 0.273] |
| Revision route | 0.539 [0.531, 0.555] | 0.775 [0.737, 0.796] |
| Revision margin | 0.986 [0.981, 0.992] | 1.080 [1.064, **1.111**] |
| Revision locate | 1.018 [1.014, 1.020] | 1.023 [1.016, 1.031] |
| Revision three | 1.018 [1.004, 1.042] | 1.049 [1.022, 1.061] |
| Revision edge | 0.722 [0.711, 0.729] | **1.539 [1.503, 1.579]** |

The revised rule missed the HW4 safety test even on the first five cases, with 15 slow groups among 200, then 55 among all 240. The corresponding HW1 counts were zero. On edge all 40 HW4 groups were slow, including 358 of 360 paired orders and 699 of 720 individual orders. [Independent counting](blind/revision/work.py) found 11,328 omitted actions and exactly as many zero-increment bound updates per solve. The [isolated test](../permanent/zero/protocol.md) investigates the cost of rounding at zero. Discount one, weak competition, and hardware behavior all limit automatic selection. Radio and route qualified on both machines. The new simulated location problem did not.

First independent workers took 1.68 s and 3.09 s, with peak RSS 6,608 KiB and 3,132 KiB on HW1 and HW4. Revised workers took 27.09 s and 51.69 s at 6,588 KiB and 3,460 KiB. Times exclude compilation and transfer. The main and independent sets are different statistical families. Treat the repeated cases as robustness checks. The two threshold designs are closed. New evidence would need to address recurring work near the guard, including identical actions and variable discounts.

## Reproduction

The [revision builder](revision/compile.py) reconstructs the first or second worker in a private tree. Run from the repository root. The previous library must also be reconstructed before collecting the original source inventory. The commands below use an isolated checkout of that tree so extra modules in the current solver do not enter the old inventory.

```bash
set -eu
d=crates/bench/compare/compute/width/screening
p=$(mktemp -d)
python3 -BS "$d/permanent/prior.py" "$p/previous"
mkdir -p "$p/previous/crates/bench/compare/compute"
cp -R crates/envs "$p/previous/crates/"
cp -R crates/bench/compare/compute/width "$p/previous/crates/bench/compare/compute/"
python3 -BS - "$p" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
for name, key in [
    ("first", "4d365a7568c8e6888aef6464708baaa78bef7d7e08be8483b0e03e17087ae2a4"),
    ("second", "0b73708fce884c734b4f5199e42ec3948e9dac784eb476f11660e9c6d1a95b48"),
    ("alpha", "b1a8b05303db21decfd9482d443b2d155464e830ac175c07bddd9743c86d0d04"),
    ("beta", "a746c083fdd2bc647a249cba246a33ffd0fdaf1ea42149169e791a4ae1cb9a65"),
]:
    (p / name).write_bytes(bytes.fromhex(key))
PY
a=$d/default
cpu=$(python3 -BS -c 'import os; print(min(os.sched_getaffinity(0)))')
python3 -BS "$a/evaluate.py" "$p/first" "$p/second" > "$p/order1"
python3 -BS "$a/revision/assess.py" "$p/alpha" "$p/beta" > "$p/order2"
for n in 1 2; do
    flag=
    if [ "$n" = 1 ]; then flag=--first; fi
    python3 -BS "$p/previous/$a/revision/compile.py" "$p/build$n" $flag
    "$p/build$n/differential"
    taskset -c "$cpu" "$p/build$n/clock" < "$p/order$n" > "$p/main$n.tsv"
    b="$a/blind"
    driver="$b/blind.rs"
    if [ "$n" = 2 ]; then
        b="$b/revision"
        driver="$p/driver.rs"
        python3 -BS "$b/stage.py" > "$driver"
    fi
    python3 -BS "$b/review.py" schedule > "$p/extra$n"
    rustc --edition=2024 -O -Cstrip=symbols "$driver" \
        --extern base="$p/build$n/libarbolearn-base.rlib" \
        --extern prior="$p/build$n/libarbolearn-prior.rlib" -o "$p/challenge$n"
    taskset -c "$cpu" "$p/challenge$n" < "$p/extra$n" > "$p/blind$n.tsv"
done
python3 -BS "$a/evaluate.py" "$p/first" "$p/second" "$p/main1.tsv"
python3 -BS "$a/revision/assess.py" "$p/alpha" "$p/beta" "$p/main2.tsv"
```

Repeat with the other host. Pass both files to the last two readers for a cross-host comparison. Use `python3 -BS "$b/review.py" check ARM X86 --detail` from each matching blind directory. The second study also supplies [directed checks](blind/revision/preflight.rs), a [development cost grid](revision/development.md), and its [reader](revision/pressure.py). Use Rust 1.101.0 with the same target flags for the ordinary and baseline arms. Raw reports remain outside version control. File digests are in [records.sha256](records.sha256).
