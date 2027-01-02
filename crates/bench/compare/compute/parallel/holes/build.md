# Check Sparse Action Layouts

The [builder](build.py) reuses the [paired worker](../tracking/worker.rs) with a separate [table generator](world.rs) and [column adapter](adapter.rs). It checks each edit point in a private copy. Both arms retain the [same root configuration](../waves/adapter.rs), decision checks, and clock order.

## Build and Check

Use the private directory `w` from the [paired build](../tracking/build.md). The following host check needs only its CPU pair. Run at the repository root.

```sh
p=crates/bench/compare/compute/parallel
python3 -BS "$p/holes/build.py" --work "$w/holes-cpu" \
  --cpu --paired-rsp "$w/cpu/paired.rsp"
rustc --edition=2024 --test -Dwarnings -O @"$w/cpu/paired.rsp" \
  "$p/holes/world.rs" -o "$w/holes-test"
"$w/holes-test"
cat > "$w/maps" <<'TABLE'
a 3 32 1 817 T16 0 dense
b 8 32 4 817 T4 1 prefix
c 16 128 8 817 F16 2 holes
d 31 32 1 817 P16 3 chance
e 32 128 3 817 U16 4 holes
f 33 32 2 817 T16 5 chance
TABLE
"$w/holes-cpu/worker" --check < "$w/maps"
```

For device measurements use the four cached library pairs from the [reverse build](../crossover/build.md). These commands relink the worker only. Run one executable at a time. Add `--check` for the host comparison.

```sh
python3 -BS "$p/holes/build.py" --work "$w/holes-ab" --paired-rsp "$w/ab/paired.rsp"
python3 -BS "$p/holes/build.py" --work "$w/holes-ba" --paired-rsp "$w/ba/reverse.rsp" --reverse
python3 -BS "$p/holes/build.py" --work "$w/holes-aa" --paired-rsp "$w/aa/identical.rsp" --control-pair
python3 -BS "$p/holes/build.py" --work "$w/holes-bb" --paired-rsp "$w/bb/both.rsp" --candidate-pair
"$w/holes-ab/worker" < "$w/maps"
```

## Read the Records

The last input field selects the layout. Width must be 3, 8, 16, 31, 32, or 33. The [paired worker format](../tracking/build.md) defines the remaining fields and checks. The output places the layout just after the player count.

```text
key width budget rows map_seed mode order_seed layout
cpu key width budget rows map_seed mode order_seed players layout roots_hex actions_hex columns_hex
cell key width budget rows map_seed mode order_seed players layout tree_bytes pack_a_ns pack_b_ns setup_a_ns setup_b_ns labels_a_ns labels_b_ns roots_hex actions_hex columns_hex
clock key group pass position arm ns
```

## Generate the Table

Each of eight layers has 1,024 states. In layer `l`, state `1024*l+j` uses player `(l+j) % players`. All 1,024 roots at layer zero are decisions with positive weights in every slot. State 8,192 is an extra absorbing decision with player zero, all slots legal, unit weights, self-loops, zero rewards, and zero predictions. Every edge has discount one. All other states draw independent utility coordinates, with no constraint on their sum.

| Layout | Players | Legal Slots on Layers 1 to 7 | Chance Rows per Layer |
| --- | --- | --- | --- |
| `dense` | 1 | Every slot | 0 |
| `prefix` | 2 | A prefix | 0 |
| `holes` | 3 | A random subset | 0 |
| `chance` | 3 | Prefix for even `floor(j/8)`, random subset otherwise | 128 |

A chance row satisfies `j % 8 == (3*l) % 8` in the last layout on layers 1 to 7. This fraction describes table rows. Search traffic can reach chance nodes at a different rate. Player count, support distribution, and chance handling can vary together. Compare paired implementations within a layout.

Use [the project generator](../../../../../../src/rng.rs) with one stream per purpose. For stream `i`, initialize `Rng::new((i << 32) | map_seed)`. Draw states in increasing order. Populate slots in prefix or shuffled order and utility coordinates in increasing player order. Each `index(n)` selects from zero through `n-1`.

| Stream | Draw |
| --- | --- |
| 1 | A variable degree is `1 + index(width)`. Fixed full rows skip this draw. |
| 2 | For random subsets, start in numeric order. For each `i` from `width-1` down to 1 swap slot `i` with `index(i+1)`. Use the first entries up to the chosen degree. |
| 3 | Draw `x = index(256)` per legal slot. Assign weight `1 + x % 16`, except that later slots in the draw order of an interior decision get zero when `x < 16`. The first stays positive. The table normalizes each row. |
| 4 | Each legal edge through layer 6 chooses `index(1024)` in the next layer. Every layer 7 edge goes to state 8,192. |
| 5 | Each value coordinate is `(index(33)-16)/32` using signed, real arithmetic. |
| 6 | Use the same formula separately for each reward coordinate of each legal edge. |

The absorbing state consumes no draws. A separate root stream starts at `0xa03218b300000000 + map_seed`. It samples without replacement from an ascending list by `index(len)` and `swap_remove`, consuming one further `next_u64()` after each draw for compatibility with the paired adapter. Only the state ID enters the search.

## Count Work

The worker checks `rows * budget` root visits. These visits do not measure interior edge traversals, chance allocations, or model evaluations. The static table makes no neural inference calls. Each arm prepares a separate dense tree even when legal slots are sparse. The worker checks that both report the same byte count and that it matches this expression.

```text
rows * (budget + 1) * (4 * (6 + width) + real * (1 + 3 * players + width))
```

The scalar width `real` is four bytes in `F16` and eight in the other modes. The count covers tree storage for one arm. Model columns, outputs, driver allocations, and compiler caches are separate. Packing includes the conversion to single precision in `F16`.
