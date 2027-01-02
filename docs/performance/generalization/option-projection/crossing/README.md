# A Crossing That Changes During Execution

**Reviewing a skill helped when crossing on red ended the episode. The same schedule still lost to the primitive actor on 158 of 224 fits.** Validation kept 33 reviewed policies. Every one improved mean discounted return, yet one introduced 53 new failures. The reason was a restart that moved the crossing between checks.

The [earlier study](../) changed seeds on familiar tasks. This [new environment](../../../../../crates/bench/compare/options/projection/crossing.rs) adds a light that changes independently of the action. The [protocol](protocol.md) and [its checksum](protocol.sha256) were fixed before running the new task. The source skill, candidate policies, and selection rules stayed frozen. Each target fit used 4,096 uniform episodes under its own dynamics. The results include adaptation of the primitive actor to the target.

The agent starts at column 0 on green and needs eight advances. It can also wait. Entering one designated column on red either leaves the agent in place (**stop**) or ends the episode with zero reward (**fail**). After each step the light changes with probability 1/4. Every policy and both laws share the same sequence of light changes for as long as they run. Only arrival at column 8 pays one. J is the average return on 1,024 test starts with discount 0.97 and a 64-step limit.

## Two Predictions

P observes position and color. G sees only position. L lets P start the frozen skill when their first commands agree. The skill sees only position. R adds checks against P before commands 2, 4, 8, 16, 32, and 64 of each invocation. It interrupts on disagreement.

For each [training block](../../../../../crates/bench/measurements/index.md#general-option-projection), average each difference in J over all seven crossing positions. Then subtract the stop result from the fail result. Both predictions required a mean above +0.01 and a one-sided sign probability at most 0.0125 in each of two panels. Each panel has 16 disjoint blocks. All 16 cleared the margin in each comparison. The conditional probability was 1/65,536 for each test under independent fair signs at the margin. The [summary](../../../../../crates/bench/measurements/samples.md) (`summary.csv`) reports standard errors across blocks.

| Difference | Panel | Mean Change | Standard Error | Smallest Change | Block |
| --- | --- | ---: | ---: | ---: | ---: |
| Review, R minus L | First | +0.169494 | 0.004750 | +0.129159 | 2208 |
| Review, R minus L | Second | +0.176238 | 0.004248 | +0.144422 | 2316 |
| Visibility, P minus G | First | +0.286073 | 0.008180 | +0.214360 | 2203 |
| Visibility, P minus G | Second | +0.282573 | 0.005215 | +0.261474 | 2313 |

With stop, P, G, L, and R tied on all 224 fits. With fail, P beat G on 223 fits and tied once. L tied W, the skill with G as its outer actor, on every fit under both laws. Once either actor committed to the whole traversal, the skill could no longer use the color information that gave P its advantage.

## Which Commands Were Checked

With fail, R beat L on 195 fits and tied on 29. Against P, R averaged −0.102263. The table pools both panels by crossing column. The [position data](../../../../../crates/bench/measurements/samples.md) (`positions.csv`) separate the two panels and include S, which checks only the second command.

| Column | R Minus L | R Minus P | R versus P, Wins / Ties / Losses |
| ---: | ---: | ---: | ---: |
| 2 | +0.178689 | 0 | 0 / 32 / 0 |
| 3 | +0.122880 | −0.134882 | 0 / 0 / 32 |
| 4 | +0.279572 | −0.009725 | 10 / 0 / 22 |
| 5 | +0.216264 | −0.090173 | 0 / 0 / 32 |
| 6 | +0.086176 | −0.215662 | 0 / 0 / 32 |
| 7 | +0.030506 | −0.269778 | 0 / 0 / 32 |
| 8 | +0.295976 | +0.004378 | 23 / 1 / 8 |

The narrow selector A chose between P and L. The wider selector V also considered S and R. Both used the largest positive mean gain over P on 256 paired validation starts. A always kept P. V chose R on 33 fits, all with fail at column 4 or 8. It kept P on the other 415. V's mean gain over P under fail was +0.004005 in the first panel and +0.005638 in the second.

The [work counts](../../../../../crates/bench/measurements/samples.md) (`costs.csv`) include every inactive start. The common training logs cost 29,454,817 physical steps per pass. The two reports repeated them to check P and L. Validation took 2,181,112 steps for A and 4,318,902 for V, so the selectors had different costs. F checked every continuation and reproduced P's actions on all 573,440 validation and test starts. F spent 5,105,231 actor calls in testing against P's 4,867,480. Each of the 237,751 interruptions required the actor to resume on the same draw.

## Where Review Failed

The following diagnoses use the [individual fits](../../../../../crates/bench/measurements/index.md#general-option-projection) after selection. The [independent replay](../../../../../crates/bench/compare/options/projection/crossing/trace.py) rebuilds the primitive actor from first visits and checks both P and R against the recorded validation gains and test results.

- **A tie without progress.** At column 8 in block 2203, P learned to wait at the start under both colors. L never started. P and R both timed out on all 1,024 tests.
- **A missed crossing.** At column 6 in block 2211, R took the sixth command without checking. It lost 523 episodes to P, and the fit lost 0.343879 in J. Validation rejected R. P waited one step on seed 221120063. It finished on step 9.
- **A failure after selection.** At column 8 in block 2313, R gained 0.043529 in validation. Test J rose from 0.595424 to 0.645978, a gain of 0.050554 with paired standard error 0.006002. R won 530 episodes and tied 441. It also failed on 53 starts that P completed. On seed 231320644, R interrupted on physical step 4 and restarted on step 5. Entry to column 8 on step 9 was command 5 of that invocation. R crossed on red. P waited and finished on step 10.

The [failure list](../../../../../crates/bench/measurements/index.md#general-option-projection) contains the worst rejected case and all 53 additional failures after selection. Every additional failure came after a restart. In 35 cases the crossing fell on command 5 after one interruption. In 18 it fell on command 3 after three interruptions. A schedule tied to invocation length cannot guarantee a check at a particular physical hazard. This evidence supports keeping the review schedule experimental.

## Can the First Disagreement Predict a Failure?

The [replay](../../../../../crates/bench/compare/options/projection/crossing/trace.py) checks two histories chosen after the experiment. In both, P and R first disagree on command 3 after two right commands with zero reward. Compare continuing R to adding just one check there. The extra check interrupts and executes P's choice. Both branches then use R with the usual restart rules and the same random draws by physical step.

| Fit and Observation History | Only Continuing Succeeds | Only Interrupting Succeeds | Both Succeed | Both Fail |
| --- | ---: | ---: | ---: | ---: |
| Fail 8, block 2313. Columns 0, 1, 2 on green, red, red | 25 | 1 | 161 | 6 |
| [Slippery bend, block 2110](../../../../../crates/bench/measurements/index.md#general-option-projection). Top row, columns 0, 0, 1 | 18 | 7 | 18 | 11 |

On crossing seed 231320082, continuing wins in 8 steps while waiting loses on step 11. On [231320912](../../../../../crates/bench/measurements/index.md#general-option-projection), continuing loses on step 15 and waiting wins in 14. On the bend, only continuing right wins on 211020021. Only interrupting to move down wins on 211020135.

Within each pair the entire observable history is identical at the decision. Keeping R afterward, a deterministic choice between these actions must lose at least 7 of the 193 matching crossing tests and 18 of the 54 matching bend tests. These are retrospective bounds on two subsets of 1,024 starts per fit. Another continuation or a policy optimized for expected return could still help.

## Verify the Evidence

Run the [analysis](../../../../../crates/bench/compare/options/projection/crossing/audit.py) from the repository root with Python 3.11 or later. The [reference calculation](../../../../../crates/bench/compare/options/projection/crossing/reference.py) replays the uniform policy from the repository's [random stream implementation](../../../budget/menus/means/oracle.py). It checks all 573,440 uniform starts in aggregate, bounds every test return by the earliest feasible arrival on the same light sequence, and checks 894 rows where the skill controlled every step.

```sh
set -eu
archive=$PWD/docs/performance/generalization/option-projection/crossing
scripts=crates/bench/compare/options/projection/crossing
(cd "$archive" && sha256sum --check protocol.sha256)
python3 -BS "$scripts/audit.py" "$archive"
python3 -BS "$scripts/reference.py" "$archive"
python3 -BS "$scripts/trace.py" "$archive"
```

To regenerate all 4,928 raw rows on Linux, continue in the same shell. The [runner](../../../../../crates/bench/compare/options/projection/crossing/panels.py) uses the Rust test executable for both reports. The [manifest](panels.sha256) covers 16 four-block files. Both release runs on x86-64 matched byte for byte. Each script compares existing tables and writes only missing ones.

```sh
out=$(mktemp -d)
cargo test --locked --release -p arbolearn --example options --no-run --message-format=json > "$out/build.json"
binary=$(python3 -BS - "$out/build.json" <<'PY'
import json, sys
with open(sys.argv[1]) as lines:
    (binary,) = [r["executable"] for r in map(json.loads, lines)
                 if r.get("executable") and r["target"]["name"] == "options"]
print(binary)
PY
)
python3 -BS "$scripts/panels.py" "$binary" "$out"
(cd "$out" && sha256sum --check "$archive/panels.sha256")
python3 -BS "$scripts/audit.py" "$archive" --raw "$out"
```

In the fit table, single policy letters store J. The columns `a` and `v` name the selected policy. The `_gain` columns give validation gains over P. The `east` field identifies W or L rows with one invocation covering every episode. The R counts and worst seed compare R against P. In the position table, a pair such as `rl` gives R minus L. The suffix `_losses` counts fits with lower test J, using the [original tolerance](../protocol.md).
