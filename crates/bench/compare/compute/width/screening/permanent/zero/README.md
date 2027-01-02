# Reproduce the Zero-Increment Trial

The [protocol](protocol.md) tests a shortcut on the earlier explicit solver. The [decision and measured costs](../README.md#rejected-arithmetic-change) cover the two hosts. Generate an independent source tree for each side and distinct Rust metadata for the two libraries. Run from the project root, with `cpu` set to an available pinned core.

```bash
set -eu
d="$PWD/crates/bench/compare/compute/width/screening/permanent"
p=$(mktemp -d)
python3 -BS "$d/prior.py" "$p/prior"
cp -R "$p/prior" "$p/trial"
(cd "$p/trial" && GIT_CEILING_DIRECTORIES="$p" git apply "$d/zero/increment.patch")
for variant in prior trial; do
    rustc --edition=2024 -O --crate-name=arbolearn --crate-type=rlib -Cmetadata="$variant" \
        --cfg 'feature="rl"' --cfg 'feature="learning"' \
        "$p/$variant/src/lib.rs" -o "$p/libarbolearn-$variant.rlib"
done
python3 -BS "$d/zero/stage.py" > "$p/driver.rs"
rustc --edition=2024 -O -Cstrip=symbols "$p/driver.rs" \
    --extern base="$p/libarbolearn-trial.rlib" \
    --extern prior="$p/libarbolearn-prior.rlib" -o "$p/worker"
python3 -BS "$d/../default/blind/revision/review.py" schedule > "$p/schedule"
taskset -c "$cpu" "$p/worker" < "$p/schedule" > "$p/result.tsv"
```

Use both hosts with the same schedule. Save the AArch64 and x86-64 tables as `arm.tsv` and `x86.tsv` respectively. In the same shell run

```bash
python3 -BS "$d/zero/assess.py" arm.tsv x86.tsv
```

The original tables yield `shortcut gate False`. Both runs passed the numerical checks. The time benefit on Edge was too small on HW1. Keep the original operation in production.
