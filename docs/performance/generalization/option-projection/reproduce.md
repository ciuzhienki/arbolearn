# Reproduce the Projection Panels

Run from the repository root on a copy containing the [archive](README.md). The experiment uses the Rust options example and no external simulator or model service. The [archive check](../../../../crates/bench/compare/options/projection/archive.rs) reads the 12 result files. It checks coverage, work identities, validation picks, paired comparisons, and the original P and L results against their replay. A separate live assertion compares the complete primitive action sequence of F with P on every start.

## Check the Archive

The small tests rebuild the source skill without rerunning the target fits. The [summary script](../../../../crates/bench/compare/options/projection/effects.py) uses the Python standard library.

```sh
set -eu
suite=observed::projection
archive=$PWD/docs/performance/generalization/option-projection
run_options() {
  cargo test --locked --release -p arbolearn --example options "$@"
}
run_options "$suite::" -- --test-threads=1
run_options "$suite::archive::verify" -- --ignored --exact
python3 -BS crates/bench/compare/options/projection/effects.py "$archive" | cmp "$archive/effects.csv" -
```

## Repeat or Resume

Continue in the same shell on Linux. The script prints a scratch directory. To resume after an interruption, set `PROJECTION_OUT` to that directory and run the two code blocks again. Each raw CSV must match its entry in the [manifest](panels.sha256). A missing or partial file triggers just that panel. Each new file is checked before it replaces the partial output. The last step compares all 12 rebuilt files with the archive.

```sh
out=${PROJECTION_OUT:-$(mktemp -d)}
printf '%s\n' "$out"
mkdir -p "$out/views" "$out/review"
while read -r digest file; do
  name=${file%-*}
  test_name=${file%.csv}
  part=${test_name#*-}
  dir=views
  filter="$suite"
  if [ "$name" = review ]; then
    dir=review
    filter="$filter::review"
  fi
  if [ ! -f "$out/$file" ] || ! printf '%s  %s\n' "$digest" "$out/$file" | sha256sum --check --status; then
    log="$out/$test_name.log"
    run_options "$filter::$part" -- --ignored --exact --test-threads=1 --nocapture > "$log"
    grep -Fq 'test result: ok. 1 passed' "$log"
    grep -E '^(task,block,|dry-|slippery-|key-)' "$log" > "$out/$file.part"
    printf '%s  %s\n' "$digest" "$out/$file.part" | sha256sum --check
    mv "$out/$file.part" "$out/$file"
  fi
  if [ "$part" = smoke ]; then continue; fi
  awk -F, -v dir="$out/$dir" '
    NR == 1 { header=$0; next }
    {
      start=1+4*int(($2-1)/4)
      file=dir "/" start "-" (start+3) ".csv"
      if (!written[file]++) print header > file
      print > file
    }' "$out/$file"
done < "$archive/panels.sha256"
for name in views review; do
  for file in "$archive/$name"/*.csv; do
    cmp "$file" "$out/$name/$(basename "$file")"
  done
done
```

The archived runs used release mode on x86-64 Linux. The repetitions used a single compiled test executable for all panels, including the original and follow-up smoke blocks. The two smoke blocks are excluded from the reports. Each of the seven outputs matched the earlier run byte for byte. A checksum mismatch leaves the fresh output under `.csv.part` for inspection.

## Reading a Row

The [view study](views.md) stores six rows per task and block. The [review study](README.md) stores five. Each file covers four successive blocks. The [protocol](protocol.md) defines all IDs and seeds. The two studies share the training seeds and physical test starts only on blocks 2001 through 2016.

| Fields | Meaning |
| --- | --- |
| `task`, `block`, `arm` | One fitted target and the policy evaluated on it |
| `train_steps` | Physical cost of one log shared by every arm in a fit. Count this once. |
| `p_keys`, `g_keys`, `p_covered`, `g_covered` | Visited keys and keys with at least one first-visit sample per legal primitive in the original and projected views |
| `actor`, `base` | Primitive decision policy and primary comparison arm in the view study. The review study uses P for both. |
| `validation_n`, `validation_gain`, `selected` | Validation episodes, mean advantage over the primary comparator, and label to deploy. In the view study U, P, and G keep themselves. For the review study every row names the same winner. |
| `test_n`, `raw`, `j` | Held-out episodes, mean undiscounted reward, and mean discounted return of the row's own arm, including rejected arms |
| `steps`, `decisions` | Physical transitions and outer decisions over all starts |
| `offers`, `queries` | Separate first-command previews and command queries during execution. A query can return control without acting. |
| `starts`, `option_steps`, `active` | Invocations, physical transitions inside the skill, and episodes with at least one invocation |
| `checks`, `interrupts` | Additional calls to the primitive actor during execution and disagreements that returned control |
| `failures`, `timeouts` | Episodes without reaching the goal and the subset stopped at the horizon |
| `delta`, `se`, `wins`, `ties`, `losses` | Mean gain, paired standard error, and episode counts against the primary comparator |
| `worst_seed`, `worst_delta` | Earliest test seed attaining the smallest paired gain and the gain on that episode |
| `vs_w` or `vs_l` and suffixes | Mean paired difference against W or L, its standard error, and counts of wins and losses |
| `recovered`, `forgone` | Episodes where L lost to P and this arm at least tied P, or where L beat P and this arm at most tied P |

Cost columns with the `validation_` prefix count the validation phase only. Sum them over the arms required by the selector. The review analysis records all nine counts for both phases. The view study records steps and active episodes in validation. Outer actor calls equal decisions plus checks. Physical steps equal decisions minus starts plus option steps.

The [task summary](../../../../crates/bench/measurements/samples.md) (`effects.csv`) uses two-letter prefixes with the candidate first and the comparator second. For example, `rl_mean` averages R minus L, while `va_se` is the paired standard error of V minus A over fitted blocks. A selects between P and L. V also admits S and R. The `both` rows combine only the two new panels. The columns `higher`, `tied`, and `lower` count fits.
