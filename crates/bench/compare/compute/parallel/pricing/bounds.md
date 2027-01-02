# Work and Storage Bounds for Quote Updates

Let N be the number of orders, W the number of lanes per order, and M = NW. Let K be the number of changed quotes and D the number of affected orders. The [model](README.md) allows 1 to 4,096 orders, 2 to 257 lanes, prior weights 1 to 8, and prices 0 to 15. The dispatcher has no forecast for the next quote. These bounds concern exact output on every admissible feed. A known generator, a trusted change list, or approximate answers can change the problem.

## What Must Be Read

Consider an order whose hubs all return zero, with equal positive priors. All previous prices are zero and all newly delivered prices are two. Change just one incoming price from two to one. Both possible incoming vectors differ from the previous one at every slot. The optimal value changes by one and the prior value by 1/W. Fix the solver's execution on the all-two vector and change an entry that it did not read. Even an adaptive reader then receives identical observations on these two inputs. Its answer must be wrong on one of them. The [executable example](test_prices.rs) checks every position of a 65-lane menu.

Consequently a dense feed with independently variable entries requires M price observations in the worst case for either service. In fact for the three-rule request a single unknown price always affects the prior expectation because its prior weight is positive. Even validation that an untrusted dense snapshot is unchanged may require reading every slot. A max-only implementation can sometimes stop early if it has a certificate that the unread lanes cannot improve the current result. The example rules out such a shortcut in the worst case.

For a complete sparse list, the preceding construction needs a change. In a two-lane order with both old prices zero, replacing only the first by either one or two keeps the max value at zero and the second lane best. Instead set all old prices to 15. Fix any K listed indices and replace each by two. Changing one replacement to one now changes both values in its order, even if some slots remain unchanged at 15. Both lists contain exactly K changes. The same adaptive argument requires K price observations in the worst case. The [sparse tests](test_updates.rs) show the failed and corrected constructions. This argument places no logarithmic lower bound on per-change work. An unchanged certificate alone permits constant decision work. All three cases require writing N complete root records per requested rule for this service. Returning a borrowed cache handle would change that contract.

These statements count scalar entries in the supplied representation. They give neither a byte lower bound for an arbitrary compression scheme nor a mandatory transfer volume for a device with its own price source. A vector instruction can inspect many entries at once.

## Achievable Work

Both parties receive the same choice of static preprocessing. Preparing one byte of intercepts per slot takes linear work once. The first filled quote book takes one more linear pass. Later requests have the following costs, excluding the common output copy.

| Input and Method | Price or Record Validation | Additional Work |
| --- | --- | --- |
| Dense scan | M | M slot reductions for fused or max, 3M for separate |
| Dense comparison | M | At most M byte comparisons and DW slot reductions when scanning the affected rows together |
| Change list with scans | K | K replacements and DW slot reductions when scanning the affected rows together |
| Change list with a tournament | K | K replacements, K leaf reductions, and at most K × ceil(log₂ W) merges |
| Change list with a winner cache | K | At most 2K old and new reductions plus at most DW reductions in full scans |
| Trusted unchanged message | Zero | Zero |

For dense input the tournament also compares rows. It rebuilds each changed row with W leaf reductions and W − 1 merges. The tree stores its W leaves at positions W through 2W − 1 in a row of 2W entries. The unused position zero simplifies indexing. Internal nodes combine integer totals and the larger of two ranked candidates. Associativity and commutativity permit the irregular shape at widths other than powers of two. Each tie goes to the smaller original slot. These operations make the root identical to a fresh scan after every complete change list. A list of changes in the same row marks distinct parents in a five-word bitmap, stopping at the first marked node. Its ancestors have already been marked. The service merges marked nodes in descending index order so children are ready first. A single replacement walks the path directly. A full row rebuild costs W − 1 merges. The number of merges never exceeds the smaller of D(W − 1) and K × ceil(log₂ W).

For the winner cache, subtract the old contributions of the entire batch and add the replacements. Let a be the original winning rank, b the best removed rank, and c the best replacement. Rank includes the slot, making it unique. If b is smaller than a, the winner survives and the new rank is max(a, c). Otherwise, c at least a certifies the new winner. In the remaining case scan the affected row once. The test is sufficient and conservative. The three-rule service checks the three score winners and the forward policy mode. The prior mode and prior total mass are static. Fully replaced rows skip the old contributions and rebuild directly. If F rows are fully replaced and L other rows require new scans, the reduction count is 2(K − FW) + (F + L)W.

Consider K = N. One change per order gives D = N. Concentrating the same number of changes into consecutive slots from a row boundary gives D = ceil(N/W). For 1,024 orders and width 257, the scans evaluate 263,168 and 1,028 slots respectively. The tree evaluates 1,024 leaves in either case. Spread has 8,192 to 9,216 merges. Cluster has three full rows and 253 changes in the fourth. The four rows require exactly 1,022 distinct merges. Fewer leaves do not imply lower latency. A three-pass implementation can vectorize better than a fused loop, and a scan can cost less than scattered tree writes.

## Exact Range

Each root score is between −15 and 18. The forward score is at most 14, so the shift exponent is in [0, 29]. The largest single forward weight is 2³². With 257 slots the total is less than 2⁴¹, and the absolute weighted sum is bounded by 257 × 15 × 2³², less than 2⁴⁴. The signed numerator and unsigned denominator fit in 64 bits. Prior weights sum to at most 2,056, and the absolute prior numerator is at most 30,840. The max-only winner fits in 16 bits including a nine-bit reversed slot. Adding 16 to scores makes every legal candidate positive above the empty identity. A forward winner uses a 64-bit key for the weight and its nine-bit reversed slot.

The compiled CPU service stores two bytes per lane for terms and current prices plus one cached answer per order. Both development builds use 24 bytes per rule. The winner cache adds 48 bytes per order for three rules or two bytes per order for max. Each tree entry adds 48 bytes for the three-rule service or two bytes for max. Thus at 4,096 × 257 the three-rule arrays use 2,400,256 bytes without the tree and 103,456,768 with it. Max with its tree uses 6,414,336 bytes. These numbers exclude the initial network, generator, allocator slack, and caller output. Measure actual resident memory separately.

## Transfer Accounting

For a prospective device with a resident plan and host-fed changes, the literal dense array uses M bytes, the replacement list uses 4K bytes, and the unchanged message has no price payload. An index and four price bits fit in 25 bits at the largest shape. A compact numerical response with two 64-bit integers and two 16-bit indices uses 20 bytes per rule and root. Actual host and device formats can cost more. A tree or cache already on the host can sometimes answer without launching a device kernel.

Given sustainable upper limits U and V in bytes per second for uploads and downloads, a serialized path needs at least `incoming / U + outgoing / V` seconds for these literal transfers. With overlap use the larger term. These expressions assume no extra framing and ignore launch and arithmetic costs. A measured average bandwidth is insufficient to prove such a hardware bound. A speed claim needs an end-to-end measurement including validation, updates, queue completion, and delivery at the chosen representation.
