# Exact CPU Decisions

This [single-threaded service](exact.rs) uses the same [board](../../../src/othello/board.rs) and [solver](../../../src/othello/solver.rs) as the [earlier study](../endplay/protocol.md). Its unit of work is a host request for one action per board. It uses no neural predictions or training data. Solving to the end can require very different amounts of work across positions. Compare latency and decision quality on common inputs. No equal visit count, model-call budget, or hardware cost is implied.

## Search and Verification

A process reads 128 records once from standard input. Each line contains four decimal integers in the order mover discs, opponent discs, player, and consecutive passes. The first 64 boards have four vacancies and the rest have eight. Each follows a placement, has zero consecutive passes, and permits at least two placements. Bit zero is the first square and the slot increases across each row. Values are wins (1), draws (0), or losses (−1) for the root mover.

A request creates a fresh solver, iterates the legal bits in ascending order, and evaluates each child from its new mover's perspective. Negate that value at the root. Stop on the first win. If there is no win, the solver inspects all placements. It keeps the first best action. Report the number inspected. This counts root moves only. A forced pass below a candidate remains part of the solve.

The solver can share bounds within one request. It creates a transposition table only when a public value query starts with at least eight vacancies. Action serving starts those queries on **children** with three or seven vacancies, so the table stays empty. Nothing carries solved values between requests. Each timed call includes root move generation, search, and the returned vector of actions, scores, and work counts. Input parsing, validation, clock reporting, and output serialization are outside that interval.

Only after the last service request, process five calls `solver::values` separately on each **root**. This generates complete labels, including all untried actions. It allocates 128 table entries at eight vacancies. The two passes share the underlying game rules and solver. The [reader](solution.py) checks exact coverage against the supplied legal sets, the earliest optimal choice, score, and expected number of trials. Use the [separate Python solver](boards.py) to verify the label values independently. Keep its cost separate.

## Schedule and Costs

Run six fresh CPU processes in sequence. Each process first measures a request at indices 0 and 64 for each size. The `first` rows cover one warm-up request per size and vacancy count. Only one of the four is the first call in the process. For `warm` requests use all 32 single positions at every fourth index from 0 through 124 and four contiguous batches of 32 starting at 0, 32, 64, and 96. Even processes run the two phases in increasing size and index order. Odd processes reverse the entire request list within each phase. Within a batch solve positions in input order.

| Phase | Size | Requests per Vacancy Count | Roots per Vacancy Count |
| --- | ---: | ---: | ---: |
| First | 1 | 6 | 6 |
| First | 32 | 6 | 192 |
| Warm | 1 | 96 | 96 |
| Warm | 32 | 12 | 384 |

The 240 requests cover 1,356 root occurrences. The eight summary rows count occurrences including repetitions. The `unique` column counts distinct input tuples. A hit includes optimal ties, so an unavoidable loss can also be a hit. The `actions` and `legal` columns count inspected and available root placements. Report total, mean, median, nearest-rank 95th percentile, and maximum request times in nanoseconds. Divide the total by root occurrences for `ns_per_root`. For groups of six or twelve requests the 95th percentile equals the maximum. Repetitions share inputs and a host.

## Reproduction

Set `core` to the matching compiled Arbolearn library and `w` to a private work directory containing the common `boards.txt`. Use a single logical CPU for the parent process and children. The pure Python [tests](test_solution.py) use synthetic clocks and require no saved output. Run from the repository root.

```sh
d=crates/bench/compare/compute/parallel/transport
python3 -BS "$d/test_solution.py"
rustc --edition=2024 -O -Ccodegen-units=1 -Dwarnings \
  --extern "arbolearn=$core" "$d/exact.rs" -o "$w/exact"
"$w/exact" 5 < "$w/boards.txt" > "$w/example.txt"
```

The last command is a standalone example with full labels. The measured runner uses `solution.run(exe, boards_file, folder)` to create a fresh folder with `p0.txt` through `p5.txt` and `runtime.json`. Each transcript starts with its process number, then gives 40 requests and the per-root decisions. In `p5.txt` the next line gives the full label time in nanoseconds, followed by all 128 labelled positions. The JSON records process time intervals, child CPU times, and binary and transcript digests. Run no other child processes concurrently under that parent. Use `solution.check(folder, boards, legal)` to recover the ordered labels and all eight rows without invoking Rust.
