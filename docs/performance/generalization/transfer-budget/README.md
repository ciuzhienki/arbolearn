# What a Safety Check Costs in CliffWalking

Reusing the first step of each completed simulation avoided all falls in a deterministic 64-step test. Across 37,888 paired starting states, return improved on 644. It stayed unchanged on the rest. **Four starts lost a goal while earning a higher return.** The penalty for one fall is larger than the cost of spending the entire episode walking.

## What Triggered the Comparison

In the [four additional panels](../replication/README.md), 32 visits with a corridor skill scored below one visit on eight of 128 seeds. The [Rust replay](../../../../examples/generalization/metered.rs) records the executed primitive actions, score, roots and simulated steps for all 16 episodes. Six losses were longer successful paths. Seed 1876012 went from −14 to −149, with one fall and 50 steps. Seed 1876031 went from −14 to −64 and ran out of time. Those episodes replan at each decision. The new comparison freezes a policy at every live state to give each menu the same work before evaluation.

## Fixed Model Calls

The [initial experiment](protocol.md) uses two panels of 128 seeds. Each policy spends 96 or 768 calls to the one-step model in each of 37 states. The same skill library from 16 demonstrations is available for all transferred runs. Its source planner used 194 initial and 3,036 recurrent rows. Acquisition and evaluation are separate from the decision budgets. The search charges one call per primitive step, including each step inside a skill. It spends any remainder on a final simulation but only counts completed simulations in the vote.

The paid check probes one step per legal command and spends the remaining calls on search. It vetoes a command that would fall immediately. The alternative comes from the ordinary visit and mean readout over safe visited commands, with the first safe legal command as fallback. Keeping the shortened search's original vote lets us decompose the change into two parts. The first measures displaced search. The second measures the veto at exactly the same visit counts.

Mean return changes below average over the 37 starts within a seed. The first and second panels start at 2277001 and 2387001. The [summary](../../../../crates/bench/measurements/samples.md) (`summary.tsv`) also includes standard errors, reset results, goals, falls, incomplete simulations, and paired loss counts.

| Comparison | Calls per State | First Panel | Second Panel |
|---|---:|---:|---:|
| Add the skill to full search | 96 | +57.65 | +81.91 |
| Add the skill to full search | 768 | +32.54 | +38.07 |
| Pay for probes with the skill | 96 | +27.48 | +4.87 |
| Of which, displaced search | 96 | −5.71 | −5.03 |
| Of which, veto | 96 | +33.19 | +9.90 |
| Pay for probes with the skill | 768 | +6.73 | +4.08 |

At 96 calls with skills, paying for probes reduced average return on 45 and 30 seeds. The veto alone never reduced return. Displacing a simulation can change a safe recommendation as well. For example, a 24-step simulation requires the full remaining 24 calls even if only four of those calls were reserved for probes.

## Reusing a First Step

The [follow-up](reuse.md) uses independent panels beginning at 2477001 and 2587001. It records the first primitive transition for the command visited in each completed simulation. The veto uses only observed commands and leaves the full search vote untouched when safe. It makes zero additional model calls. The original decisions and work counts reproduced byte for byte after adding this instrumentation.

| Menu | Calls | First Panel Change ± SE | Second Panel Change ± SE | Wins / Ties / Losses against Full Search |
|---|---:|---:|---:|---:|
| Primitive | 96 | +31.92 ± 8.84 | +59.93 ± 18.27 | 149 / 107 / 0 |
| With skill | 96 | +10.75 ± 3.96 | +12.86 ± 5.04 | 45 / 211 / 0 |
| Primitive | 768 | +18.21 ± 5.93 | +12.86 ± 4.71 | 58 / 198 / 0 |
| With skill | 768 | +5.54 ± 2.65 | +6.73 ± 2.95 | 12 / 244 / 0 |

These are 1,024 seed-level comparisons, with 37 starting states each. Against the paid check the same policies won 116 pairs, tied 794, and lost 114. Saving a probe does not guarantee that the extra simulation helps.

### Why Return Can Improve While Success Falls

The [offline check](review.py) reconstructs the entire deterministic menu. The transferred command moves right along the safe row from states 24 through 33 and stops at 35. No later step of that command can fall. Primitive commands finish in one step. A path without a fall therefore stays unchanged. If a path would fall, the original remaining return is at most −100 at the first veto. The revised path earns at least −64, even when it misses the goal. This bounds the gain from below by 36. The smallest observed gain was 49.

The reuse rule gained 75 goals and lost four. With skills and 96 calls, seed 2477073 lost the goal from states 16 and 28. Seeds 2587096 and 2587098 lost it from states 27 and 34 respectively. In each case the original policy fell, reset, then reached the goal. The revised policy stayed safe until timeout. The return bound depends on the penalty, horizon, deterministic dynamics, and verified skill paths. In a [slippery version](slippery/README.md), a veto using every observed first step reduced expected return in 116 of 1,024 comparisons. A missed fall can leave the agent trapped at reset.

## Reproduce

Run from the repository root in Bash. The two archives store tagged CSV records. A `source` record gives demonstration and inference counts. The `menu` records map state and command to primitive digits and reward. A `path` record stores seed, visits, executed digits, score, roots, and model calls. The `root` records give seed, state, skill availability, cap, probe count, three commands (full, shortened, guarded), then completed visits and discarded steps for the full and shortened runs. The second archive adds the reused command and a bit mask of observed command IDs. Primitive digits follow the task order up, right, down, left. Command IDs use the reversed source order, with 4 denoting the skill.

```sh
set -o pipefail
d=docs/performance/generalization/transfer-budget
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
for check in collect reuse
do
  file=decisions
  if [[ $check == reuse ]]; then file=reuse; fi
  cargo test --release --locked --example generalization "control::metered::$check" -- \
    --exact --ignored --nocapture --test-threads=1 |
    grep -E '^(source|menu|path|root),' | cmp <(xz -dc "$d/$file.csv.xz") -
done
```
