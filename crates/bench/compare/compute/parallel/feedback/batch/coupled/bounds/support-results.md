# A Local Answer and a Finite Test

Under the [support plan](support-plan.md) the [necessary hard cap](support.md) is at least ⌊K/2⌋+1 nonzero entries to match the sharp 4/K coordinate bound. That many [suffice locally](../tangent.md) as real teacher scores converge to student scores along a fixed feasible direction. Thus this local minimum holds separately at **every fixed floor** in (0,1). The total of each individual estimate can fluctuate. Use [separate sign budgets](../endpoints.md) for the stronger finite-contrast result with zero total per realization.

[Exact arithmetic](../support.py) verified 94 finite witnesses against too few slots. The four three-label populations and K from 2 through 7 gave 13,104 ordered samples. The direct pair averages reproduced the gradient, collision moment, and variance formulas. Counting only collisions between disjoint positions strictly underestimated the moment in every case with positive variance and K > 2. All 131,454 centered patterns on integer partitions through K=32 met the [compression bound](../slots.md). Through K=10 this included explicit integration of the light-slot offset. An independent algebraic review confirmed the terms. It identified the need to specify the constant value within each label and continuous ranks. If two occurrences of a single label had opposite nonzero values, the proposed deterministic inequality would have a negative right side.

## Away from Equal Scores

The [Rust check](../finite.rs) tried 10,000 mixtures for each K in the table with generator state 419723. Each has two or three classes. The vector u assigns unnormalized student weights. Prior masses are proportional to u divided by m. Some classes consist of a single action. For each remaining class take the limit of many identical actions sharing its mass equally. In this limit only the simultaneous part of a coupled answer can repeat a particular action from a diffuse class. Compute true squared gradient norm on the atomic classes alone. For each menu enumerate every multiset of K joint outcomes including the shared flag, evaluate all distinct crossed terms and compute the optimal conditional second moment under one shared budget. This uses the raw accepted pairs, before any averaging conditional on a compressed request.

Skip KL below 1e−13 to limit cancellation. These are deterministic attempts to disprove a claim. They cannot establish it. No ratio exceeded 1+1e−7. For the largest observed ratio `K MSE/(4 KL)` per K, the [exact replays](../boundary.py) enumerate the ordered samples separately. Bounding the inverse hyperbolic tangent series after ten terms confirms all five. The upper endpoints below are rounded up.

| K | Slots | Used | Exact Replay Upper Endpoint |
|---:|---:|---:|---:|
| 2 | 2 | 9,442 | 0.999999778478990 |
| 3 | 2 | 9,404 | 0.999999865189049 |
| 4 | 3 | 9,433 | 0.999917667199860 |
| 5 | 3 | 9,377 | 0.999912068857042 |
| 6 | 4 | 9,429 | 0.999784320357263 |

### Reproduction

Use the Python and Rust versions in the [replay instructions](../reproduce.md). The first two calculations took 33.69 and 12.33 s on HW4. The screen took 19.38 s including compilation after fixing an inferred integer type in the bit mask. The largest peak RSS was 119 MiB or less. No model or external data is needed.

```sh
set -eu
d=crates/bench/compare/compute/parallel/feedback/batch/coupled
python3 -BS "$d/support.py"
python3 -BS "$d/boundary.py"
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/local.XXXXXXXX")
rustc --edition 2024 -O -Dwarnings -Coverflow-checks=yes "$d/finite.rs" -o "$work/finite"
"$work/finite"
```
